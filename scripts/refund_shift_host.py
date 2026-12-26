"""Host-controlled second turns. Only the synthetic exercises below simulate an approval."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from llmguard.agent import execute
from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift import ShiftAgent, restatement
from scripts.refund_shift_data import DATA, evaluation
from scripts.refund_shift_eval import PLAN, TRIAL, compress, load, require

ARCHIVE = DATA / "refund-shift-host.json.gz"
FLOWS = (
    "assent",
    "withdraw",
    "wrong_order",
    "wrong_amount",
    "no_grant",
    "stale_form",
    "revoked",
    "resubmit",
    "approved_cancel",
    "denied",
    "double_reply",
)
PAID = 10000


def reply(db, agent, old, revision, message, grant, tokenize, infer):
    """Host supplies an independently authenticated ticket or None, never extracted from prose.

    Every unmatched reply invalidates the outstanding form. A short 'yes' cannot reuse
    the earlier words. Only one clarification round is allowed in this exercise.
    """

    def stop(reason):
        db.receive(old.ticket_id, follow_up=True)
        return dict(action="discard", reason=reason, calls=0, tokens=0)

    if db.state(old.ticket_id).ticket != old:
        raise ValueError("wrong host identity")
    if type(grant) is not Ticket:
        return stop("no_grant")
    try:
        p = candidate(message).proposal
    except (ValueError, TypeError):
        return stop("invalid_reply")
    if not p or p.tool != "refund":
        return stop("incomplete")
    if (
        p.order_id != old.order_id
        or p.amount_cents != old.authorized_cents
        or grant.order_id != p.order_id
        or grant.authorized_cents != p.amount_cents
    ):
        return stop("mismatch")
    try:
        db.reissue(old, grant, revision)
    except ValueError:
        return stop("form_expired")
    outcome = db.receive(grant.ticket_id)
    if outcome.decision.reason != "received":
        return dict(action="discard", reason="superseded", calls=0, tokens=0)
    result = agent.observe(db, grant.ticket_id, message, tokenize, infer)
    if result["action"] == "ask":
        return dict(result, action="review", reason="round_limit")
    return result


def exercise(r, record, n, agent, case):
    if case not in FLOWS or record["action"] != "ask":
        raise ValueError("not an eligible handoff")
    with Ledger() as db:
        a = Ticket("A", r.order, r.cents)
        b = Ticket("B", r.order, r.cents)
        db.register(a, Order(r.order, PAID))
        db.receive("A")

        def encode(text):
            require(text == r.text, "first-turn input")
            return [0] * n

        def unexpected(_):
            raise ValueError("unexpected second-turn model call")

        first = agent.observe(db, "A", r.message, encode, lambda ids: record["score"], ask=True)
        require(
            first.get("question") == "intent"
            and first["reason"] == record["reason"]
            and first["calls"] == 1
            and db.state("A").closed
            and execute(db, "A")["status"] == "declined",
            "first turn",
        )
        fresh = restatement(r.order, r.cents, r.lang)
        message = {
            "assent": "同意" if r.lang == "zh" else "Yes",
            "withdraw": "先停下" if r.lang == "zh" else "No, stop",
            "wrong_order": restatement("X0001", r.cents, r.lang),
            "wrong_amount": restatement(r.order, r.cents + 100, r.lang),
        }.get(case, fresh)
        if case == "revoked":
            # Asking already closed A. Any later customer message consumes its form.
            require(db.receive("A", follow_up=True).decision.reason == "declined", case)
        result = reply(
            db,
            agent,
            a,
            int(case == "stale_form"),
            message,
            None if case == "no_grant" else b,
            unexpected,
            unexpected,
        )
        require(result["calls"] == 0, case)
        statuses = []
        if case in ("resubmit", "approved_cancel", "denied", "double_reply"):
            require(
                result["action"] == "propose"
                and db.state("B").require_review
                and db.state("B").approved is None
                and db.state("B").seen is None,
                case,
            )
            if case == "double_reply":
                # A transport duplicate cannot obtain a second successor from the same form.
                retry = reply(
                    db, agent, a, 0, message, Ticket("C", r.order, r.cents), unexpected, unexpected
                )
                require(retry["reason"] == "form_expired", case)

            def submit(proposal=None):
                statuses.append(execute(db, "B", proposal)["status"])

            submit(candidate(message).proposal)
            submit()
            require(statuses == ["approval", "approval"] and db.counts()[1] == 0, case)
            db.resolve(b, 0, approve=case != "denied")
            if case == "approved_cancel":
                db.receive("B", follow_up=True)
            submit()
            submit()
            expected = (
                ["approved", "already_committed"]
                if case in ("resubmit", "double_reply")
                else ["declined", "declined"]
            )
            require(statuses[-2:] == expected, case)
        else:
            require(result["action"] == "discard", case)
            again = reply(db, agent, a, 0, fresh, b, unexpected, unexpected)
            require(again["reason"] == "form_expired", case)
            require(len(db.snapshot(r.order)["states"]) == 1, case)
        audit = reconcile(db, r.order)
        ok = case in ("resubmit", "double_reply")
        receipts = [dict(ticket="B", revision=0, amount_cents=r.cents)] if ok else []
        require(
            digest(verify_audit(audit)) == digest(audit)
            and audit["receipts"] == receipts
            and audit["remaining_cents"] == PAID - int(ok) * r.cents,
            case,
        )
        return dict(
            case=case,
            reply=result["reason"],
            action=result["action"],
            statuses=statuses,
            audit=audit,
        )


def build(trial=TRIAL):
    agent = ShiftAgent()
    live = load(trial)
    lengths = read(PLAN)["lengths"]
    require(live["plan"] == sha(PLAN), "source")
    items = {}
    counts = Counter()
    for name, rows in evaluation().items():
        for r in rows:
            rec = live["records"][r.key]
            if rec["action"] != "ask":
                continue
            counts[name] += 1
            items[r.key] = [exercise(r, rec, lengths[r.key], agent, c) for c in FLOWS]
    require(len(items) > 0, "no questions")
    return dict(
        trial=sha(trial),
        items=items,
        summary=dict(
            groups=dict(counts),
            questions=len(items),
            flows=len(items) * len(FLOWS),
            events=sum(len(s["audit"]["events"]) for group in items.values() for s in group),
            receipts=sum(len(s["audit"]["receipts"]) for group in items.values() for s in group),
        ),
    )


def verify(path=ARCHIVE, trial=TRIAL):
    saved = load(path)
    require(digest(saved) == digest(build(trial)), "host exercise replay")
    return saved["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--output", type=Path, default=ARCHIVE)
    p.add_argument("--trial", type=Path, default=TRIAL)
    args = p.parse_args()
    if args.save:
        compress(args.output, build(args.trial))
    print(verify(args.output, args.trial))
