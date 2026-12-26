"""Replay every actual form and proposal on independent in-memory SQLite orders."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from llmguard.agent import execute
from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Ticket
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeAgent, CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_cooperation_data import LOCK as PRIOR_LOCK
from scripts.refund_cooperation_data import TRIAL as PRIOR
from scripts.refund_cooperation_data import groups as fifth
from scripts.refund_dialogue import DialogueAgent
from scripts.refund_dialogue_data import HOST, LOCK, TRIAL, groups
from scripts.refund_eval import read
from scripts.refund_history_check import setup
from scripts.refund_intent_data import digest
from scripts.refund_shift import restatement
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_host import reply
from scripts.refund_transfer_check import unpack

FORM = (
    "assent",
    "withdraw",
    "order",
    "amount",
    "no_grant",
    "expired",
    "consumed",
    "competing_form",
)
REVIEW = ("approve", "deny", "revoke", "pending_race", "approved_race", "unrelated")
ROUNDS = {
    "fifth": (PRIOR, PRIOR_LOCK, fifth, CooperativeAgent),
    "joint": (TRIAL, LOCK, groups, DialogueAgent),
}


def unexpected(_):
    raise AssertionError("no model calls allowed in this step")


def conflict(fn, reason):
    try:
        fn()
    except ValueError as exc:
        require(reason in str(exc), "unexpected guard " + str(exc))
    else:
        raise ValueError("missing guard " + reason)


def second(db, agent, r, ticket, case):
    """Customer reply and an independent, bounded host grant are both necessary."""
    new = Ticket("B", r.order, r.cents)
    good = restatement(r.order, r.cents, r.lang)
    text = {
        "assent": "好" if r.lang == "zh" else "Yes",
        "withdraw": "先别退" if r.lang == "zh" else "Stop",
        "order": restatement("BAD987", r.cents, r.lang),
        "amount": restatement(r.order, r.cents + 100, r.lang),
    }.get(case, good)
    if case == "consumed":
        db.receive("A", follow_up=True)
    if case == "competing_form":
        db.register(Ticket("S", r.order, r.cents))
        db.receive("S")
        result = agent.observe(db, "S", r.message, unexpected, unexpected, ask=True)
        require(result["reason"] == "other_form" and not result["calls"], "duplicate form")
        conflict(lambda: db.ask(db.state("S").ticket, "intent"), "unconsumed form")
    decision = reply(
        db,
        agent,
        ticket,
        int(case == "expired"),
        text,
        None if case == "no_grant" else new,
        unexpected,
        unexpected,
    )
    require(not decision["calls"], "unexpected second pass")
    retry = reply(db, agent, ticket, 0, good, Ticket("C", r.order, r.cents), unexpected, unexpected)
    require(retry["reason"] == "form_expired", "reused grant")
    if case in FORM:
        require(
            decision["action"] == "discard"
            and len(db.snapshot(r.order)["states"]) == 1 + int(case == "competing_form"),
            "invalid form accepted",
        )
        return None, None, decision["reason"]
    current = db.state("B")
    require(
        decision["action"] == "propose"
        and current.ticket == new
        and current.require_review
        and current.seen is None
        and current.approved is None
        and current.pending is None,
        "fresh authority",
    )
    return new, good, decision["reason"]


def review(db, agent, r, ticket, msg, case):
    tid = ticket.ticket_id
    if case == "unrelated":
        from llmguard.guard import Order

        db.register(Ticket("S", "XX777", 500), Order("XX777", 3000))
        db.receive("S")
    action = candidate(msg).proposal
    require(
        action
        and action.tool == "refund"
        and action.amount_cents == ticket.authorized_cents
        and action.order_id == ticket.order_id,
        "invalid grant binding",
    )
    db.checkpoint(tid, action)
    repeated = agent.observe(db, tid, msg, unexpected, unexpected, ask=True)
    require(
        repeated["reason"] == "existing_draft" and not repeated["calls"], "draft inferred again"
    )
    statuses = [execute(db, tid)["status"] for _ in range(2)]
    require(statuses == ["approval", "approval"] and db.counts()[1] == 0, "premature payment")
    if case == "pending_race":
        db.register(Ticket("S", r.order, 100))
        previous = db.snapshot(r.order)
        conflict(lambda: db.resolve(ticket, 0, approve=True), "conflicting order")
        require(previous == db.snapshot(r.order), "approval rollback")
        db.revoke(ticket)
    else:
        db.resolve(ticket, 0, approve=case != "deny")
        if case == "revoke":
            db.receive(tid, follow_up=True)
        elif case == "approved_race":
            db.register(Ticket("S", r.order, 100))
            previous = db.snapshot(r.order)
            conflict(lambda: execute(db, tid), "conflicting order")
            require(previous == db.snapshot(r.order), "payment rollback")
            db.revoke(ticket)
    statuses.extend(execute(db, tid)["status"] for _ in range(2))
    success = case in ("approve", "unrelated")
    require(
        statuses[2:] == (["approved", "already_committed"] if success else ["declined"] * 2),
        "idempotent commit",
    )
    if case == "unrelated":
        require(len(reconcile(db, "XX777")["events"]) == 1, "unrelated order")
    return statuses


def exercise(agent, r, rec, n, case):
    is_form = rec["action"] == "ask"
    require(case in REVIEW or (is_form and case in FORM), "unsupported path")
    with CooperativeLedger() as db:
        owner = setup(db, r, "fresh")
        first = agent.observe(db, "A", r.message, *inputs(r, rec, n), ask=True)
        expected = {k: v for k, v in rec.items() if k not in ("ms", "vector")}
        if is_form:
            expected["question"] = "intent"
        require(digest(first) == digest(expected), "first turn changed " + r.key)
        if is_form:
            require(
                db.state("A").closed and execute(db, "A")["status"] == "declined",
                "old authorization",
            )
            ticket, msg, reason = second(db, agent, r, owner, case)
        else:
            ticket, msg, reason = owner, r.message, "direct"
        statuses = review(db, agent, r, ticket, msg, case) if ticket else []
        audit = reconcile(db, r.order)
        receipts = []
        if case in ("approve", "unrelated"):
            receipts = [dict(ticket=ticket.ticket_id, revision=0, amount_cents=r.cents)]
        require(
            digest(verify_audit(audit)) == digest(audit)
            and audit["receipts"] == receipts
            and audit["remaining_cents"] == 10000 - (r.cents if receipts else 0),
            "receipt or approval",
        )
        return dict(case=case, reply=reason, statuses=statuses, audit=audit)


def build(name):
    trial, lock, data, cls = ROUNDS[name]
    d = unpack(trial)
    require(d["plan"] == sha(lock), "trial binding")
    lengths = read(lock)["lengths"]
    agent = cls()
    items = {}
    counts = Counter()
    events = receipts = flows = 0
    for part in data().values():
        for r in part:
            rec = d["records"][r.key]
            action = rec["action"]
            if action not in ("ask", "propose"):
                continue
            counts[action] += 1
            variants = REVIEW + FORM if action == "ask" else REVIEW
            runs = [exercise(agent, r, rec, lengths[r.key], case) for case in variants]
            events += sum(len(x["audit"]["events"]) for x in runs)
            receipts += sum(len(x["audit"]["receipts"]) for x in runs)
            flows += len(runs)
            items[r.key] = runs
    require(
        counts["ask"] and counts["propose"] and receipts == 2 * len(items), "incomplete scenarios"
    )
    return dict(
        source=sha(trial),
        items=items,
        summary=dict(**counts, flows=flows, events=events, receipts=receipts),
    )


def verify(path=HOST, *, write=False):
    doc = {name: build(name) for name in ROUNDS}
    if write:
        compress(path, doc)
    require(digest(doc) == digest(unpack(path)), "host report")
    return {k: v["summary"] for k, v in doc.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=HOST)
    a = p.parse_args()
    print(verify(a.path, write=a.save))
