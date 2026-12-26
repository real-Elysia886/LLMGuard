"""A replacement is a separate, review-only capability in the original ledger."""

import copy
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from llmguard.audit import reconcile
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.verify import verify
from llmguard.workbench import Workbench


def missing(folder):
    lab = Workbench(folder, planner="student")
    r = lab.run(
        dict(action="start", order="PX903", paid=10000, authorized=6000, request="PX903 请退款。")
    )
    assert r["question"] and r["closed"] and not r["approved"]
    assert [e["reason"] for e in verify(r["audit"])["events"]] == ["received", "clarification"]
    return r["run"]


def test_replacement_restart_stale_approval_and_duplicate(tmp_path):
    key = missing(tmp_path)

    def step(op, tid="REPLY", **kw):
        result = Workbench(tmp_path, planner="student").run(
            dict(action=op, run=key, ticket=tid, **kw)
        )
        verify(result["audit"])
        return result

    assert step("view", "MAIN")["question"]
    with pytest.raises(ValueError):
        step("reissue", "MAIN", revision=0, authorized=6001)
    step("other", "MAIN")
    with pytest.raises(ValueError):
        step("reissue", "MAIN", revision=0, authorized=3000)
    assert step("reissue", "MAIN", revision=1, authorized=3000)["awaiting_request"]
    assert step("view")["awaiting_request"]
    response = step("plan", request="PX903 请退我 30 元。")
    assert response["review"] and response["audit"]["remaining_cents"] == 8800
    with pytest.raises(ValueError):
        step("approve", "MAIN", revision=1)
    assert not step("resume", "MAIN")["committed"]
    assert step("approve", revision=1)["approved"]
    assert step("resume")["committed"]
    retry = step("retry")
    assert retry["audit"]["remaining_cents"] == 5800 and retry["status"] == "duplicate"
    assert len(retry["audit"]["receipts"]) == 2
    for field, value in [("next_ticket", "OTHER"), ("authorized_cents", 3001)]:
        bad = copy.deepcopy(retry["audit"])
        next(e["action"] for e in bad["events"] if e["reason"] == "reissued")[field] = value
        with pytest.raises(ValueError):
            verify(bad)
    assert "请退我".encode() not in (tmp_path / (key + ".db")).read_bytes()


def test_clarification_can_be_cancelled(tmp_path):
    key = missing(tmp_path)
    lab = Workbench(tmp_path, planner="student")
    output = lab.run(dict(action="followup", run=key, request="取消"))
    assert output["question"] is None and output["closed"]
    assert not verify(output["audit"])["receipts"]
    with pytest.raises(ValueError):
        lab.run(dict(action="reissue", run=key, revision=0, authorized=10))


def test_withdrawal_cannot_reopen_via_clarification(tmp_path):
    lab = Workbench(tmp_path, planner="student")
    out = lab.run(
        dict(
            action="start",
            order="PX903",
            paid=10000,
            authorized=6000,
            request="PX903 不要再退 60 元。",
        )
    )
    assert not out["question"] and not out["review"]
    with pytest.raises(ValueError):
        lab.run(dict(action="reissue", run=out["run"], revision=0, authorized=10))


def test_only_one_worker_can_issue_new_ticket(tmp_path):
    path = tmp_path / "race.db"
    prev = Ticket("T01", "M990", 3200)
    with Ledger(path) as db:
        db.register(prev, Order("M990", 6000))
        db.receive("T01")
        db.ask(prev, "amount")
        for bad in [Ticket("NEW", "OTHER", 100), Ticket("NEW", "M990", 3201), prev]:
            with pytest.raises(ValueError):
                db.reissue(prev, bad, 0)
    barrier = Barrier(4, timeout=6)

    def worker(i):
        with Ledger(path) as client:
            barrier.wait()
            try:
                client.reissue(prev, Ticket("N" + str(i), "M990", 1500), 0)
            except ValueError:
                return False
            return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(worker, range(4))) == 1
    with Ledger(path) as db:
        checked = verify(reconcile(db, "M990"))
        assert len(checked["grants"]) == 2 and not checked["receipts"]
        assert all(g["require_review"] for g in checked["grants"])
        assert db.state("T01").closed
