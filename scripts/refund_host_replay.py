"""Verify all recorded inbox decisions against isolated synthetic host outcomes."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_agent import Router, snapshot
from scripts.refund_agent_dialogues import CASES, PAID, replay, require
from scripts.refund_eval import read
from scripts.refund_inbox_check import RECORD, partitions
from scripts.refund_intent_data import digest
from scripts.refund_trial import LOCK

ARCHIVE = Path("evidence/refund-host-replay.json.gz")
COMMIT = {"resume", "clarify", "late"}
EXPECTED = {"inquiry": (128, 15), "test": (160, 16), "previous": (192, 40)}
PHASE_AFTER = {
    "received": "new",
    "approval": "awaiting_review",
    "confirmed": "approved_pending_commit",
    "approved": "committed",
    "already_committed": "committed",
    "suspended": "withdrawn",
    "revoked": "withdrawn",
    "declined": "closed",
    "clarification": "closed",
}


def intake(db, router, row, saved, length):
    """Reproduce admission from text and the recorded score, without a label or approval."""
    db.register(Ticket("A", row.order, row.cents), Order(row.order, PAID))
    require(db.receive("A").decision.reason == "received", row.key)
    before = db.snapshot(row.order)
    calls = 0

    def step(event, result=None):
        state, context, _ = snapshot(db, "A", False)
        events, receipts = db.counts()
        return dict(
            event=event,
            ticket="A",
            phase=context.phase,
            message=row.message,
            result=result,
            events=events,
            receipts=receipts,
            balance=state.order.available,
        )

    def tokenize(text):
        require(text == row.text, row.key)
        return range(length)

    def score(ids):
        nonlocal calls
        calls += 1
        require(calls == saved["calls"] == 1 and len(ids) == saved["tokens"], row.key)
        return saved["teacher"]

    received = step("received")
    result = router.observe(db, "A", row.message, tokenize, score)
    require(db.snapshot(row.order) == before and not result["stale"], row.key)
    require(digest(result["decision"]) == digest(saved) and calls == saved["calls"], row.key)
    require(result["eligible"] is saved["keep"], row.key)
    if result["eligible"]:
        return None
    return dict(
        case="no_proposal",
        key=row.key,
        lang=row.lang,
        score_replays=calls,
        steps=[received, step("observe", result)],
        audit=reconcile(db, row.order),
    )


def validate(item, row, saved):
    case = item["case"]
    where = f"{row.key} / {case}"
    audit = item["audit"]
    steps = item["steps"]
    require(case in (CASES if saved["keep"] else ("no_proposal",)), where)
    require(item["key"] == row.key and item["lang"] == row.lang, where)
    require(digest(verify_audit(audit)) == digest(audit), where)
    paid = row.cents - 1 if case == "balance" else PAID
    expected_order = "ALT001" if case == "scope" else row.order
    require(audit["opening"]["order_id"] == expected_order, where)
    require(audit["opening"]["paid_cents"] == paid, where)
    events = audit["events"]
    approvals = [e for e in events if e["reason"] == "confirmed"]
    commits = [e for e in events if e["reason"] == "approved"]
    if case in COMMIT:
        ticket = "B" if case == "clarify" else "A"
        require(
            audit["receipts"] == [dict(ticket=ticket, revision=0, amount_cents=row.cents)], where
        )
        require(len(approvals) == len(commits) == 1, where)
        approval, commit = approvals[0], commits[0]
        require(
            approval["seq"] < commit["seq"]
            and approval["action"] == {"host": "approve"}
            and approval["ticket"] == commit["ticket"] == ticket
            and approval["revision"] == commit["revision"] == 0,
            where,
        )
    else:
        require(not commits and not audit["receipts"], where)
    if case == "no_proposal":
        require([e["reason"] for e in events] == ["received"], where)
        require(not steps[-1]["result"]["eligible"], where)
    if case == "inflight":
        late = [s["result"] for s in steps if s["event"] == "discard"]
        require(
            len(late) == 1
            and late[0]["stale"]
            and not late[0]["eligible"]
            and late[0]["advice"] == "discard",
            where,
        )
    count = 0
    previous = 0
    for step in steps:
        n = step["events"]
        require(previous <= n <= len(events), where)
        previous = n
        seen = [e for e in events[:n] if e["ticket"] == step["ticket"]]
        require(bool(seen) and step["phase"] == PHASE_AFTER.get(seen[-1]["reason"]), where)
        receipts = sum(c["seq"] <= n for c in commits)
        require(
            step["receipts"] == receipts and step["balance"] == paid - receipts * row.cents, where
        )
        if result := step["result"]:
            require(step["phase"] == result["end_phase"], where)
            d = result["decision"]
            count += d["calls"]
            if d["calls"] or case == "no_proposal":
                require(step["message"] == row.message and digest(d) == digest(saved), where)
    require(previous == len(events) and steps[-1]["balance"] == audit["remaining_cents"], where)
    require(count == item["score_replays"] <= 1, where)


def run_one(router, row, saved, length):
    with Ledger() as db:
        stopped = intake(db, router, row, saved, length)
    if stopped is not None:
        variants = [stopped]
    else:
        variants = []
        for case in CASES:
            with Ledger() as db:
                variants.append(replay(db, case, row, router, saved))
    for item in variants:
        validate(item, row, saved)
    # Only the final outcome check sees the reference. No label chooses an action.
    require(row.gold or not saved["keep"], row.key)
    return variants


def generate():
    source = read(RECORD)["groups"]
    router = Router(read(LOCK))
    require(set(source) == set(EXPECTED), "partitions")
    cases = {}
    summary = {}
    for name, rows, _, lengths in partitions():
        records = source[name]["records"]
        require(set(records) == {r.key for r in rows}, name)
        expanded = []
        kept = 0
        for row in rows:
            require(row.key not in cases, row.key)
            decision = records[row.key]["decision"]
            variants = run_one(router, row, decision, lengths[row.key])
            cases[row.key] = variants
            kept += int(decision["keep"])
            expanded.extend(variants)
        require((len(rows), kept) == EXPECTED[name], name)
        summary[name] = dict(
            rows=len(rows),
            proposed=kept,
            stopped=len(rows) - kept,
            scenarios=len(expanded),
            steps=sum(len(v["steps"]) for v in expanded),
            discarded=sum(v["case"] == "inflight" for v in expanded),
            simulated_receipts=sum(len(v["audit"]["receipts"]) for v in expanded),
        )
    return dict(
        schema="llmguard.refund.host-replay.v1", inbox=sha(RECORD), summary=summary, cases=cases
    )


def record(path):
    if path.exists():
        raise FileExistsError("choose a fresh archive")
    data = json.dumps(generate(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with path.open("xb") as out:
        out.write(gzip.compress(data.encode(), mtime=0))


def load(path=ARCHIVE):
    return parse(gzip.decompress(path.read_bytes()).decode("utf8"))


def verify(path=ARCHIVE):
    stored = load(path)
    require(digest(stored) == digest(generate()), "replay archive differs")
    return stored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.record:
        record(args.output)
    print("Verified host scenarios", verify(args.output)["summary"])
