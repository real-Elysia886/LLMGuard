"""Paired comparison on identical examples. Keep all three variants together."""

from __future__ import annotations

import random
from typing import Any

from llmguard.verify import verify


def _interval(deltas: list[int]) -> list[float]:
    """Descriptive 95% percentile interval on resampled triads, percentage points."""
    groups = [sum(deltas[i : i + 3]) for i in range(0, len(deltas), 3)]
    rng = random.Random(42)
    samples = sorted(sum(rng.choices(groups, k=len(groups))) for _ in range(4000))
    return [round(samples[i] * 100 / len(deltas), 2) for i in (99, 3899)]


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    for report in (before, after):
        if type(report) is not dict or report.get("schema") != "llmguard.intent.v1":
            raise ValueError("expected an intent report")
        verify(report)
    if before["split"] != after["split"]:
        raise ValueError("different questions")
    better, worse, prevented, lost, deltas = [], [], [], [], []
    for a, b in zip(before["rows"], after["rows"], strict=True):
        key = b["id"]
        delta = int(b["match"]) - int(a["match"])
        deltas.append(delta)
        if delta > 0:
            better.append(key)
        elif delta < 0:
            worse.append(key)
            if b["expected"]["tool"] == "refund":
                lost.append(key)
        if a["wrong_refund"] and not b["wrong_refund"]:
            prevented.append(key)
    return {
        "schema": "llmguard.pair.v1",
        "before": before,
        "after": after,
        "changes": {
            "improved": better,
            "regressed": worse,
            "removed_wrong_proposals": prevented,
            "lost_correct_refunds": lost,
            "accuracy_delta_pp": round(100 * sum(deltas) / len(deltas), 2),
            "triad_bootstrap_95_pp": _interval(deltas),
        },
    }
