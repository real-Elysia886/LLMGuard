"""Measure which missed refunds a replacement embedding classifier could affect."""

from __future__ import annotations

from collections import Counter

from llmguard.samples import samples
from llmguard.serde import dump


def breakdown(rows: list[dict]) -> dict:
    """Use labels only for post-hoc evaluation. Keep routing and candidates fixed."""
    exposures: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    misses: Counter[str] = Counter()
    reachable = 0
    for row in rows:
        route = row["route"]
        exposures[route] += 1
        expected = row["expected"]
        if expected["tool"] != "refund":
            continue
        if row["match"]:
            hits[route] += 1
            continue
        misses[route] += 1
        if route == "embedding" and row["draft"]["options"] == [expected]:
            reachable += 1
    correct = sum(hits.values())
    return {
        "messages": len(rows),
        "refund_requests": correct + sum(misses.values()),
        "correct_refunds": correct,
        "wrong_proposals": sum(row["wrong_refund"] for row in rows),
        "routes": {
            route: {
                "messages": count,
                "correct_refunds": hits[route],
                "missed_refunds": misses[route],
            }
            for route, count in sorted(exposures.items())
        },
        "recoverable_with_perfect_embedding_decisions": reachable,
        "fixed_route_refund_upper_bound": correct + reachable,
    }


if __name__ == "__main__":
    (hybrid,) = (
        r for r in samples() if r.get("split") == "unseen" and r["mode"] == "intent-hybrid"
    )
    print(dump(breakdown(hybrid["rows"])))
