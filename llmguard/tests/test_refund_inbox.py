"""In-memory triage has no side effects, even with stale references."""

from __future__ import annotations

import pytest

from llmguard.audit import reconcile
from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import Ledger
from scripts.refund_advice import reviewer
from scripts.refund_agent import LOCK, Router
from scripts.refund_eval import read
from scripts.refund_inbox import Inbox
from scripts.refund_inbox_check import verify
from scripts.refund_inquiries import holdout


@pytest.fixture(scope="module")
def models():
    return Router(read(LOCK)), reviewer()


def test_archived_queue_replays_against_real_sqlite():
    report = verify()
    for name, n, calls in (("inquiry", 128, 24), ("test", 160, 30), ("previous", 192, 66)):
        batch = report[name]
        assert batch["admission"]["n"] == n
        assert batch["calls"] == calls and batch["receipts"] == 0
        assert len(set(batch["canceled"] + batch["promoted"])) == 4


@pytest.mark.parametrize("change", ["follow", "different_ticket", "revoke", "none"])
def test_old_screen_cannot_reopen_changed_ticket(models, tmp_path, change):
    row = holdout()[0]
    path = tmp_path / "queue.sqlite"
    with Ledger(path) as host, Ledger(path) as worker:
        host.register(Ticket("T", row.order, row.cents), Order(row.order, 10000))
        host.receive("T")
        q = Inbox(worker, *models)
        assert q.top(2) == [] and q.inspect("T") is None
        count = []
        result = q.submit(
            "T", row.message, lambda _: range(23), lambda ids: count.append(ids) or 0.01
        )
        assert not result["eligible"] and result["triage"]["review_pool"]
        result["triage"]["classification"]["priority"] = 42
        assert q.inspect("T") is None and q.top(1) == ["T"]
        assert q.inspect("T")["priority"] <= 1 and q.inspect("T")["masked"] == row.text
        assert q.top(0) == [] and q.inspect("T") is None
        assert q.top(1) == ["T"]
        with pytest.raises(ValueError, match="already observed"):
            q.submit("T", row.message, None, None)
        if change == "follow":
            host.receive("T", follow_up=True)
        elif change == "different_ticket":
            host.register(Ticket("S", row.order, 500))
            host.dispatch("S", Proposal("lookup", row.order))
            host.dispatch("S", Proposal("refund", row.order, 500))
        elif change == "revoke":
            host.revoke(host.state("T").ticket)
        before = host.snapshot(row.order)
        assert (q.inspect("T") is None) == (change != "none")
        assert q.top(1) == (["T"] if change == "none" else [])
        assert host.snapshot(row.order) == before and len(count) == 1
        assert len(reconcile(host, row.order)["receipts"]) == int(change == "different_ticket")


@pytest.mark.parametrize("budget", [-1, 1.5, "1", True, None])
def test_bad_budget(models, budget):
    with Ledger() as host, pytest.raises(ValueError, match="capacity"):
        Inbox(host, *models).top(budget)


def test_busy_or_unknown_ticket_never_gets_a_rank(models):
    with Ledger() as host:
        row = holdout()[0]
        host.register(Ticket("T", row.order, row.cents), Order(row.order, 10000))
        q = Inbox(host, *models)
        with pytest.raises(ValueError):
            q.submit("unknown", row.message, None, None)
        assert not q.submit("T", row.message, None, None)["eligible"]
        assert q.top(100) == [] and not q.inspect("T")
        assert host.counts() == (0, 0)
