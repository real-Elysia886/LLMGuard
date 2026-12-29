"""Replay the old audit cases with both offline planners and an actual review-only host.

Within each audit sheet take the first copy of each distinct message. The
same text can occur in two sheets. These are regression controls, not new
holdouts. No planner here has access to a model service or the answer key.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from llmguard.agent import Draft, execute
from llmguard.agent import plan_request as historical
from llmguard.audit import reconcile
from llmguard.guard import Order, Proposal, Ticket
from llmguard.next_host import handle_request, plan_request
from llmguard.session import Ledger
from llmguard.verify import verify
from scripts.refund_clarify_collect import ROOT, check, digest, load

CASES = ROOT / "evidence/clarify-audit/cases.json.gz"
FAMILIES = dict(amounts=110, quantities=80, orders=30, lookup=24, tenses=40, entities=37, intake=46)


def examples():
    rows = load(CASES)
    check(Counter(r["family"] for r in rows) == FAMILIES, "audit families")
    check(len({(r["family"], r["text"]) for r in rows}) == len(rows), "duplicate within sheet")
    labels = {r["text"]: (r["expected"], r["order"], r["cents"]) for r in rows}
    check(len(labels) == 365, "changed messages")
    for r in rows:
        check(
            r["expected"] in ("hold", "refund", "lookup")
            and (r["expected"] == "refund") == (r["cents"] > 0)
            and labels[r["text"]] == (r["expected"], r["order"], r["cents"]),
            "inconsistent label",
        )
    return rows


def classify(row: dict[str, Any], plan: Draft) -> str:
    expected = row["expected"]
    if not plan.proposal:
        return "hold" if expected == "hold" else "defer"
    return (
        "exact"
        if expected != "hold" and plan.proposal == Proposal(expected, row["order"], row["cents"])
        else "wrong"
    )


def replay(row: dict[str, Any], plan: Draft, previous: Draft) -> str:
    """Challenge the new host with the old amount or order if the old plan was wrong."""
    bad = previous.proposal if classify(row, previous) == "wrong" else None
    oid = bad.order_id if bad else row["order"]
    allowance = (bad.amount_cents if bad else row["cents"]) or 2000
    ticket = Ticket("T", oid, allowance)
    p = plan.proposal
    should_execute = (
        p is not None and p.order_id == oid and (p.tool == "lookup" or p.amount_cents == allowance)
    )
    step = "manual" if not should_execute else "review" if row["expected"] == "refund" else "read"
    with Ledger() as db:
        db.register(ticket, Order(oid, 50000), require_review=True)
        first = handle_request(db, "T", row["text"], message_id="start")
        check(
            first["draft"] == plan.document() and first["execution"]["next"] == step,
            "planner/ledger drift",
        )
        expected_events = [] if step == "manual" else [Proposal("lookup", oid)]
        if step == "review":
            expected_events.append(Proposal("refund", oid, row["cents"]))
        actual = [Proposal.from_object(ev["action"]) for ev in first["execution"]["events"]]
        check(actual == expected_events and db.counts() == (1 + len(actual), 0), "unexpected tool")
        again = handle_request(db, "T", row["text"], message_id="start")["execution"]
        check(
            again["status"] == "redelivery"
            and again["next"] == step
            and db.counts() == (1 + len(actual), 0),
            "redelivery drift",
        )
        if step == "review":
            db.resolve(ticket, 0, approve=True)
            check(db.recovery("T")["next"] == "submit", "missing approval")
            out = handle_request(db, "T", "撤回", follow_up=True, message_id="withdraw")
            check(
                out["execution"]["status"] == "suspended"
                and execute(db, "T")["status"] == "declined",
                "withdrawal",
            )
        verified = verify(reconcile(db, oid))
        check(
            not verified["receipts"] and verified["remaining_cents"] == 50000, "unexpected receipt"
        )
        return step


def run():
    rows = examples()
    results: dict[str, Counter[str]] = defaultdict(Counter)
    steps: Counter[str] = Counter()
    for row in rows:
        old, current = historical(row["text"]), plan_request(row["text"])
        for name, draft in (("old", old), ("current", current)):
            outcome = classify(row, draft)
            results[name][outcome] += 1
            results[name + "." + row["family"]][outcome] += 1
        check(classify(row, current) != "wrong", row["text"])
        steps[replay(row, current, old)] += 1
    return dict(cases=digest(rows), plans=dict(results), steps=dict(steps))


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, sort_keys=True))
