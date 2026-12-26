"""Replay real ticket transitions against recorded Q8 margins on disposable SQLite orders."""

from __future__ import annotations

import argparse
from pathlib import Path

from llmguard.agent import execute
from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.serde import parse
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_agent import Router, snapshot
from scripts.refund_agent_eval import RESULT
from scripts.refund_agent_eval import verify as verify_trial
from scripts.refund_eval import read, write
from scripts.refund_scenarios import scenarios
from scripts.refund_trial import LOCK

DIALOGUES = Path("evidence/refund-agent-dialogues.json")
SEEDS = ("SNZ007-0", "SNE008-0")
CASES = (
    "inflight",
    "resume",
    "pending_cancel",
    "approved_cancel",
    "approved_yes",
    "decline",
    "revoke",
    "clarify",
    "late",
    "amount",
    "scope",
    "balance",
    "early",
)
PAID = 10000


def require(condition, case):
    if not condition:
        raise ValueError(f"dialogue invariant failed: {case}")


def replay(db, case, row, router, recorded):
    """Only this synthetic host chooses the grant, approval and tool actions."""
    if case not in CASES:
        raise ValueError("unknown scenario")
    zh = row.lang == "zh"
    cancel = "刚才的退款先停下。" if zh else "Please cancel that refund."
    yes = "我确认，继续吧。" if zh else "Yes, please proceed."
    question = f"{row.order} 请帮我退款。" if zh else f"Please refund {row.order}."
    oid = "ALT001" if case == "scope" else row.order
    grant = Ticket("A", oid, row.cents - 1 if case == "amount" else row.cents)
    paid = row.cents - 1 if case == "balance" else PAID
    db.register(grant, Order(oid, paid))
    steps = []
    calls = 0

    def trace(event, message=None, result=None):
        state, ctx, _ = snapshot(db, grant.ticket_id, False)
        steps.append(
            dict(
                event=event,
                ticket=grant.ticket_id,
                phase=ctx.phase,
                message=message,
                result=result,
                events=db.counts()[0],
                receipts=db.counts()[1],
                balance=state.order.available,
            )
        )

    def inspect(message, later=False):
        def tokens(text):
            require(not later and text == row.text, case)
            return range(recorded["tokens"])

        def infer(ids):
            nonlocal calls
            calls += 1
            require(calls == 1 and len(ids) == recorded["tokens"], case)
            if case == "inflight":
                # The host serializes the second message while the first score is outstanding.
                require(
                    db.receive(grant.ticket_id, follow_up=True).decision.reason == "suspended", case
                )
                trace("interrupt", cancel)
            return recorded["teacher"]

        before = db.counts()
        result = router.observe(db, grant.ticket_id, message, tokens, infer, follow_up=later)
        if case != "inflight" or later:
            require(before == db.counts(), case)
        if later:
            require(result["decision"]["path"] == "state" and not result["eligible"], case)
        trace("discard" if result["stale"] else "observe", message, result)
        return result

    def follow(message, reason):
        inspect(message, True)
        outcome = db.receive(grant.ticket_id, follow_up=True)
        require(outcome.decision.reason == reason, case)
        trace(reason, message)

    require(db.receive(grant.ticket_id).decision.reason == "received", case)
    trace("received", question if case == "clarify" else row.message)
    if case == "clarify":
        missing = inspect(question)
        require(
            not missing["eligible"] and not calls and missing["decision"]["reason"] == "ambiguous",
            case,
        )
        db.ask(grant, "amount")
        trace("clarification")
        new = Ticket("B", oid, row.cents)
        db.reissue(grant, new, 0)
        grant = new
        require(db.receive(grant.ticket_id).decision.reason == "received", case)
        trace("reissued", row.message)
    if case == "early":
        follow(cancel, "suspended")
    result = inspect(row.message)
    tid = grant.ticket_id
    if case in ("scope", "amount", "balance", "early"):
        require(
            not calls
            and not result["eligible"]
            and result["decision"]["reason"] == ("withdrawn" if case == "early" else case),
            case,
        )
    elif case == "inflight":
        require(result["stale"] and result["decision"]["keep"] and not result["eligible"], case)
        require(execute(db, tid)["status"] == "declined", case)
        trace("closed_retry")
    else:
        require(result["eligible"] and calls == 1, case)
        proposal = candidate(row.message).proposal
        require(execute(db, tid, proposal)["status"] == "approval", case)
        trace("pending")
        if case == "pending_cancel":
            follow(cancel, "suspended")
        elif case == "decline":
            db.resolve(grant, 0, approve=False)
            trace("declined")
            follow(yes, "declined")
        elif case == "revoke":
            db.revoke(grant)
            trace("revoked")
        else:
            if case == "resume":
                require(execute(db, tid)["status"] == "approval", case)
                trace("retry_pending")
            db.resolve(grant, 0, approve=True)
            trace("confirmed")
            if case in ("approved_cancel", "approved_yes"):
                follow(yes if case == "approved_yes" else cancel, "suspended")
            else:
                require(execute(db, tid)["status"] == "approved", case)
                trace("committed")
                require(execute(db, tid)["status"] == "already_committed", case)
                trace("retry")
                if case == "late":
                    follow(cancel, "already_committed")
        if db.state(tid).closed:
            require(execute(db, tid)["status"] == "declined", case)
            trace("closed_retry")
    audit = reconcile(db, oid)
    should_commit = case in ("resume", "clarify", "late")
    receipts = [dict(ticket=tid, revision=0, amount_cents=row.cents)] if should_commit else []
    require(
        audit == verify_audit(audit)
        and audit["receipts"] == receipts
        and audit["remaining_cents"] == paid - int(should_commit) * row.cents,
        case,
    )
    return dict(
        case=case, key=row.key, lang=row.lang, steps=steps, score_replays=calls, audit=audit
    )


def generate():
    router = Router(read(LOCK))
    live = read(RESULT)["live"]["v3"]
    seeds = {r.key: r for r in scenarios("context") if r.key in SEEDS}
    items = []
    for key in SEEDS:
        for case in CASES:
            with Ledger() as db:
                items.append(replay(db, case, seeds[key], router, live[key]))
    return dict(
        schema="llmguard.refund.dialogues.v1",
        trial=sha(RESULT),
        items=items,
        summary=dict(
            dialogues=len(items),
            steps=sum(len(d["steps"]) for d in items),
            receipts=sum(len(d["audit"]["receipts"]) for d in items),
            score_replays=sum(d["score_replays"] for d in items),
            discarded=sum(step["event"] == "discard" for d in items for step in d["steps"]),
        ),
    )


def verify(path=DIALOGUES):
    verify_trial()
    record = parse(path.read_text(encoding="utf8"))
    if record != generate():
        raise ValueError("dialogue replay changed")
    return record["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--output", type=Path, default=DIALOGUES)
    args = p.parse_args()
    if args.record:
        verify_trial()
        write(args.output, generate())
    print("Verified in-memory dialogues", verify(args.output))
