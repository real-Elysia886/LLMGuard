"""A29. A rejected direct tool request must not consume a live clarification."""

import pytest

from llmguard.audit import reconcile
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import Ledger as HistoricalLedger
from llmguard.present_amount import PresentAmountLedger
from llmguard.session import Ledger
from llmguard.verify import verify

PARENT = Ticket("T1", "A12", 2000)
CHILD = Ticket("T2", "A12", 2000)
PROPOSALS = (
    Proposal("invalid"),
    Proposal("lookup", "A12"),
    Proposal("lookup", "B15"),
    Proposal("refund", "A12", 2000),
    Proposal("refund", "A12", 1999),
)


def start(db):
    db.register(PARENT, Order("A12", 10000))
    db.receive("T1")
    db.ask(PARENT, "amount")


def rejected(db):
    before = db.recovery("T1")
    stamp = db.stamp("A12")
    for p in PROPOSALS:
        with pytest.raises(ValueError, match="awaiting"):
            db.dispatch("T1", p)
        assert db.stamp("A12") == stamp
        assert db.counts() == (2, 0)
        assert db.recovery("T1") == before


@pytest.mark.parametrize("ledger", [Ledger, FormLedger, PresentAmountLedger])
def test_rejected_tools_preserve_the_exact_waiting_form(tmp_path, ledger):
    path = tmp_path / "form.db"
    with ledger(path) as first, ledger(path) as other:
        start(first)
        rejected(other)
        assert first.recovery("T1")["next"] == "reissue"
        if isinstance(first, FormLedger):

            def read(text):
                assert other.recovery("T1")["form"]["phase"] == "reading"
                rejected(other)
                return True

            assert first.review_amount("T1", "20元", read).confirm
            assert other.recovery("T1")["form"]["phase"] == "confirm"
            rejected(other)
    with ledger(path) as reopened:
        reopened.reissue(PARENT, CHILD, 0)
        with pytest.raises(ValueError):
            reopened.reissue(PARENT, Ticket("T3", "A12", 2000), 0)
        assert reopened.counts() == (3, 0)
        assert not verify(reconcile(reopened, "A12"))["receipts"]


def test_importing_old_rejections_does_not_restore_a_closed_authorization(tmp_path):
    path = tmp_path / "legacy.db"
    with HistoricalLedger(path) as old:
        start(old)
        assert old.dispatch("T1", PROPOSALS[1]).decision.verdict == "block"
    with FormLedger(path) as current:
        assert current.recovery("T1")["next"] == "manual"
        assert not current.review_amount("T1", "20元", lambda _: pytest.fail("no live form")).called
        with pytest.raises(ValueError):
            current.reissue(PARENT, CHILD, 0)
        assert not verify(reconcile(current, "A12"))["receipts"]
