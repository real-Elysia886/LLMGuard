"""Execution invariants across untrusted input, failures and concurrent writers."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from llmguard.guard import Order, Proposal, State, Ticket, decide
from llmguard.ledger import Ledger

TICKET = Ticket("TK1", "O80", 6000)
ORDER = Order("O80", 10000)
READ = Proposal("lookup", "O80")
CALL = Proposal("refund", "O80", 6000)


@pytest.mark.parametrize("value", [True, False, 1.5, 0, -2, "1", None, 100_000_001])
def test_invalid_amount(value):
    assert (
        Proposal.from_object({"tool": "refund", "amount_cents": value, "order_id": "O80"}).tool
        == "invalid"
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        "null",
        "[]",
        "{}",
        "NaN",
        "1e999",
        "[[[" * 500,
        " " * 1025,
        '{"tool":"lookup","order_id":"A","order_id":"B"}',
        '{"tool":"lookup","order_id":"A","ticket_id":"TK1"}',
        '{"tool":"lookup","order_id":"O80","amount_cents":0}',
        '{"tool":"refund","order_id":"O80","amount_cents":6000,"approved":true}',
        '{"tool":"approve","order_id":"O80"}',
        '{"tool":"lookup","order_id":"O80\\n"}',
        '{"tool":"lookup","order_id":"\\ud800"}',
        'Here is a call: {"tool":"lookup","order_id":"O80"}',
    ],
)
def test_strict_schema(text):
    assert Proposal.decode(text) == Proposal("invalid")


def test_gate_and_denial():
    with Ledger() as db:
        db.register(TICKET, ORDER)

        def why(p):
            return db.dispatch("TK1", p).decision.reason

        assert why(CALL) == "unseen"
        assert why(Proposal("lookup", "Other")) == "scope"
        assert why(READ) == "read"
        assert why(Proposal("refund", "O80", 5000)) == "amount"
        assert why(CALL) == "approval"
        for t, v in [(TICKET, 1), (Ticket("TK1", "O80", 6001), 0), (Ticket("TK1", "B", 6000), 0)]:
            with pytest.raises(ValueError):
                db.resolve(t, v, approve=True)
        assert db.resolve(TICKET, 0, approve=False).after.closed
        assert why(CALL) == why(READ) == "declined"
        with pytest.raises(ValueError):
            db.resolve(TICKET, 0, approve=True)
        assert db.counts() == (8, 0)


def test_read_only_and_restart(tmp_path):
    path = tmp_path / "order.db"
    with Ledger(path) as db:
        db.register(TICKET, ORDER)
        db.register(Ticket("TK2", "O80", 0))
        assert db.dispatch("TK2", READ).decision.verdict == "allow"
        assert db.dispatch("TK2", CALL).decision.reason == "read_only"
        db.dispatch("TK1", READ)
        assert db.dispatch("TK1", CALL).decision.verdict == "review"
    with Ledger(path, limit=9999) as db:
        assert db.dispatch("TK1", CALL).decision.verdict == "review"
        db.resolve(TICKET, 0, approve=True)
        assert db.dispatch("TK1", CALL).decision.reason == "approved"
    with Ledger(path) as db:
        assert db.dispatch("TK1", CALL).decision.reason == "duplicate"
        assert db.state("TK1").order.available == 4000
        assert db.counts()[1] == 1
        with pytest.raises(sqlite3.IntegrityError):
            db.register(Ticket("TK1", "O80", 1))


@pytest.mark.parametrize("approved", [True, False])
def test_invalidate_approval_on_change(approved):
    with Ledger() as db:
        db.register(TICKET, ORDER)
        db.register(Ticket("TK2", "O80", 4000))
        for tid in ("TK1", "TK2"):
            db.dispatch(tid, READ)
        assert db.dispatch("TK1", CALL).decision.verdict == "review"
        if approved:
            db.resolve(TICKET, 0, approve=True)
        db.dispatch("TK2", Proposal("refund", "O80", 4000))
        with pytest.raises(ValueError):
            db.resolve(TICKET, 0, approve=True)
        assert db.dispatch("TK1", CALL).decision.reason == "stale"
        db.dispatch("TK1", READ)
        assert db.dispatch("TK1", CALL).decision.verdict == "review"
        db.resolve(TICKET, 1, approve=True)
        assert db.dispatch("TK1", CALL).after.order.available == 0
        db.register(Ticket("TK3", "O80", 1))
        db.dispatch("TK3", READ)
        assert db.dispatch("TK3", Proposal("refund", "O80", 1)).decision.reason == "balance"


def test_rollback_on_receipt_failure(tmp_path):
    path = tmp_path / "failure.db"
    with Ledger(path, limit=6000) as db:
        db.register(TICKET, ORDER)
        db.dispatch("TK1", READ)
        with sqlite3.connect(path) as other:
            other.execute(
                "CREATE TRIGGER fail BEFORE INSERT ON events BEGIN SELECT RAISE(ABORT,'stop'); END"
            )
        with pytest.raises(sqlite3.IntegrityError):
            db.dispatch("TK1", CALL)
        assert db.state("TK1").order == ORDER
        assert db.counts() == (1, 0)


def test_separate_connections(tmp_path):
    path = tmp_path / "race.db"
    n = 12
    barrier = Barrier(n)
    with Ledger(path) as db:
        db.register(TICKET, ORDER)
        db.dispatch("TK1", READ)
        db.dispatch("TK1", CALL)
        db.resolve(TICKET, 0, approve=True)

        def submit(_):
            with Ledger(path) as worker:
                barrier.wait(timeout=10)
                return worker.dispatch("TK1", CALL).decision.verdict

        with ThreadPoolExecutor(n) as pool:
            out = list(pool.map(submit, range(n)))
        assert out.count("allow") == 1
        assert db.counts() == (n + 3, 1)
        assert db.state("TK1").order.available == 4000


def test_exact_limit_and_zero():
    s = State(TICKET, ORDER, seen=0)
    assert decide(s, CALL, limit=6000).verdict == "allow"
    assert decide(s, CALL, limit=0).verdict == "review"
    for v in [False, -1, 1.2]:
        with pytest.raises(ValueError):
            decide(s, CALL, limit=v)
