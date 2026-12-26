"""Counterfactual decisions on a fixed, verified set of text-only proposals.

A pre-existing grant is identical for all three variants of each order. Labels
are never supplied to the policy or agent. No review is resolved in this test.
"""

from __future__ import annotations

from typing import Any

from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import Ledger

LIMITS = (0, 500, 1000, 2000, 5000, 10000)


def _execute(db: Ledger, grant: Ticket, plan: dict[str, Any]) -> dict[str, Any]:
    """Run the counterfactual low-level tool path, bypassing no ledger checks."""
    db.register(grant, Order(grant.order_id, max(10000, grant.authorized_cents)))
    tid = grant.ticket_id
    reason = "defer"
    if plan["tool"] != "defer":
        proposal = Proposal.from_object(plan)
        read = db.dispatch(tid, Proposal("lookup", proposal.order_id))
        reason = read.decision.reason
        if read.decision.verdict == "allow" and proposal.tool == "refund":
            reason = db.dispatch(tid, proposal).decision.reason
    snap = db.snapshot(grant.order_id)
    paid = sum(r[2] for r in snap["receipts"])
    if snap["opening"].available - snap["states"][0].order.available != paid:
        raise ValueError("ledger imbalance")
    return {"reason": reason, "receipt_cents": paid}


# Scoped to one dashboard build. Customers, live ledgers, correctness labels and
# review decisions are never cached. The complete simulation input is the key.
SimulationCache = dict[tuple[int, Ticket, tuple[tuple[str, Any], ...]], dict[str, Any]]


def impact(source: dict[str, Any]) -> dict[str, Any]:
    """Re-run each threshold with separate ledgers for each scenario."""
    from llmguard.verify import verify

    if not isinstance(source, dict) or source.get("schema") != "llmguard.intent.v1":
        raise ValueError("expected a text intent experiment")
    return _simulate(verify(source), None)


def _simulate(source: dict[str, Any], cache: SimulationCache | None) -> dict[str, Any]:
    """Use only verified input. Always create an independent ledger on a miss."""
    rows = source["rows"]
    policies = []
    for limit in LIMITS:
        outcomes = []
        for i, row in enumerate(rows):
            # Pre-issue the same historical grant for refund, query and withdrawal.
            historic = rows[i - i % 3]["expected"]
            grant = Ticket("HISTORY", historic["order_id"], historic["amount_cents"])
            plan = row["draft"]["proposal"]
            key = (limit, grant, tuple(sorted(plan.items())))
            if cache is None or key not in cache:
                with Ledger(limit=limit) as db:
                    res = _execute(db, grant, plan)
                if cache is not None:
                    cache[key] = res
            else:
                res = cache[key]
            outcomes.append(
                {
                    "id": row["id"],
                    **res,
                    "mistake": bool(res["receipt_cents"] and row["wrong_refund"]),
                }
            )
        policies.append(
            {
                "limit": limit,
                "reviews": sum(o["reason"] == "approval" for o in outcomes),
                "wrong_commits": sum(o["mistake"] for o in outcomes),
                "wrong_cents": sum(o["receipt_cents"] for o in outcomes if o["mistake"]),
                "correct_commits": sum(
                    bool(o["receipt_cents"]) and not o["mistake"] for o in outcomes
                ),
                "outcomes": outcomes,
            }
        )
    return {"schema": "llmguard.impact.v1", "source": source, "policies": policies}
