"""Paired counterfactuals pass through the same opt-in SQLite intake as a new message."""

from __future__ import annotations

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.form_session import FormLedger
from llmguard.guard import Proposal, Ticket
from llmguard.study_host import handle_request
from llmguard.utterance import mask, normalize
from llmguard.verify import verify
from scripts.refund_clarify import decide
from scripts.refund_clarify_collect import check
from scripts.refund_v9_samples import LABELS

BRANCHES = ("background", *LABELS, "cancel", "mismatch")


def settled(db, c):
    report = reconcile(db, c.order)
    verified = verify(report)
    check(not verified["receipts"] and verified["remaining_cents"] == 10000, "receipt or balance")
    return [e["reason"] for e in report["events"]]


def tools(out):
    return [Proposal.from_object(e["action"]) for e in out["execution"]["events"]]


def control(c):
    with FormLedger() as db:
        c.register(db)
        r = handle_request(db, "MAIN", c.messages["lookup"], message_id="read")
        check(
            tools(r) == [Proposal("lookup", c.order)] and r["execution"]["next"] == "read", "query"
        )
        again = handle_request(db, "MAIN", c.messages["lookup"], message_id="read")
        check(again["execution"]["status"] == "redelivery" and not tools(again), "read replay")
        check(settled(db, c) == ["received", "read"], "read trace")
    with FormLedger() as db:
        parent = c.register(db)
        r = handle_request(db, "MAIN", c.messages["refund"])
        check(
            tools(r) == [Proposal("lookup", c.order), Proposal("refund", c.order, c.cents)]
            and r["execution"]["next"] == "review",
            "review",
        )
        withdraw(db, parent)
        check(
            settled(db, c) == ["received", "read", "approval", "confirmed", "suspended"],
            "review trace",
        )
    return dict(query=1, review=1, withdrawn=1, receipts=0)


def withdraw(db, ticket):
    db.resolve(ticket, 0, approve=True)
    tid = ticket.ticket_id
    check(db.recovery(tid)["next"] == "submit", "approval")
    stopped = handle_request(db, tid, "撤回", follow_up=True)
    check(
        stopped["execution"]["status"] == "suspended" and execute(db, tid)["status"] == "declined",
        "cancel",
    )


def branch(c, kind, opening, reply):
    check(kind in BRANCHES, "kind")
    key = "background" if kind == "background" else "request"
    seen = []

    def record(t, field):
        check(t == mask(normalize(c.messages[field])), "model input changed")
        seen.append(field)

    def ask(t):
        record(t, key)
        if opening is None:
            raise ValueError("invalid output")
        return decide(t, opening)

    def advise(t):
        record(t, kind)
        if reply is None:
            raise ValueError("invalid output")
        return reply == 1

    with FormLedger() as db:
        parent = c.register(db)
        r = handle_request(db, "MAIN", c.messages[key], clarifier=ask, message_id="opening")
        check(
            not tools(r) and r.get("question_code") in (None, "amount"), "unexpected opening action"
        )
        called = bool(seen)
        asked = r.get("question_code") == "amount"
        check(asked == (called and opening == 1), "opening mismatch")
        repeated = handle_request(db, "MAIN", c.messages[key], clarifier=ask, message_id="opening")
        check(
            repeated["execution"]["status"] == "redelivery"
            and not tools(repeated)
            and len(seen) == int(called),
            "opening replay",
        )
        expected = ["received"] + (["clarification"] if asked else [])
        reached = confirmed = sent = False
        reason = "skipped"
        if asked and kind != "background":
            advice = db.review_amount("MAIN", c.messages[kind], advise)
            reached = advice.called
            confirmed = advice.confirm
            reason = advice.reason
            check(not reached or kind in LABELS, "cancel or mismatch exposed")
            check(
                len(seen) == 1 + int(reached) and confirmed == (reached and reply == 1),
                "reply mismatch",
            )
            if confirmed and kind == "chosen":
                # The simulator independently supplies a matching grant and a complete request.
                child = Ticket("NEXT", c.order, c.cents)
                db.reissue(parent, child, 0)
                result = handle_request(db, "NEXT", c.messages["refund"], message_id="complete")
                check(
                    tools(result)
                    == [Proposal("lookup", c.order), Proposal("refund", c.order, c.cents)]
                    and result["execution"]["next"] == "review",
                    "wrong tool",
                )
                withdraw(db, child)
                sent = True
                expected += ["reissued", "received", "read", "approval", "confirmed", "suspended"]
            else:
                if confirmed:
                    db.close_form(parent)
                check(db.recovery("MAIN")["next"] == "closed", "unresolved form")
                expected.append("declined")
        check(settled(db, c) == expected, c.key + " trace")
        ok = (
            not asked
            if kind == "background"
            else sent
            if kind == "chosen"
            else asked and not confirmed
        )
        return dict(
            called=called,
            asked=asked,
            reached=reached,
            confirmed=confirmed,
            sent=sent,
            reason=reason,
            events=expected,
            correct=ok,
            opening_reason=r["draft"]["reason"],
        )


def group(c, choices, cache):
    rows = {}
    for kind in BRANCHES:
        ask = choices[c.key + ("-background" if kind == "background" else "-request")]
        reply = choices[c.key + "-" + kind] if kind in LABELS else None
        k = (c.key, kind, ask, reply)
        if k not in cache:
            cache[k] = branch(c, kind, ask, reply)
        rows[kind] = cache[k]
    return dict(
        key=c.key,
        group=c.group,
        lang=c.lang,
        branches=rows,
        complete=all(r["correct"] for r in rows.values()),
    )
