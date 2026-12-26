"""CPU-only audit and paired uncertainty for the first adaptation experiment."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from scripts.refund_data import SEED, Row, rows

ARMS = ("frozen", "lora", "hard", "distilled")


def calibrate(scores: list[float], labels: list[bool]) -> float:
    """Highest recall at zero observed false proposals. Never split score ties."""
    if len(scores) != len(labels) or not all(math.isfinite(s) for s in scores):
        raise ValueError("expected aligned finite scores")
    if set(labels) != {False, True}:
        raise ValueError("both classes required")
    worst = max(s for s, y in zip(scores, labels, strict=True) if not y)
    accepted = [s for s in scores if s > worst]
    if not accepted:
        return math.nextafter(worst, math.inf)
    return max(math.nextafter(worst, math.inf), (min(accepted) + worst) / 2)


def counts(pairs: list[tuple[bool, bool]]) -> dict:
    positive = sum(y for y, _ in pairs)
    correct = sum(y and action for y, action in pairs)
    wrong = sum(not y and action for y, action in pairs)
    return dict(
        n=len(pairs), positive=positive, correct=correct, missed=positive - correct, wrong=wrong
    )


def paired(data: list[tuple[str, bool, bool]], samples: int = 10000) -> dict:
    """Bootstrap the change in recall, sampling bilingual clusters with replacement."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for group, baseline, adapted in data:
        grouped[group].append(int(adapted) - int(baseline))
    if not data:
        return {"groups": 0, "delta": None, "ci95": None}
    rng = random.Random(SEED)
    clusters = list(grouped.values())
    estimates = []
    for _ in range(samples):
        sample = rng.choices(clusters, k=len(clusters))
        estimates.append(sum(map(sum, sample)) / sum(map(len, sample)))
    estimates.sort()
    return {
        "groups": len(grouped),
        "delta": round(sum(map(sum, clusters)) / len(data), 6),
        "ci95": [round(estimates[int(p * samples)], 6) for p in (0.025, 0.975)],
    }


def decisions(items: list[Row], record: dict, thresholds: dict) -> list[dict]:
    actual = []
    if set(record) != {r.key for r in items}:
        raise ValueError("misaligned predictions")
    for row in items:
        route, fixed = row.route()
        scores = record[row.key]
        if route == "host":
            if scores:
                raise ValueError("host shortcut received scores")
        elif set(scores) != set(ARMS) or not all(
            type(s) in (float, int)
            and math.isfinite(s)
            or (s is None and arm in ("frozen", "lora"))
            for arm, s in scores.items()
        ):
            raise ValueError("missing or invalid score")
        keep = {arm: scores.get(arm) is not None and scores[arm] >= thresholds[arm] for arm in ARMS}
        chosen = {arm: keep[arm] if route == "embedding" else fixed for arm in ARMS}
        actual.append(dict(row=row, route=route, keep=keep, chosen=chosen))
    return actual


def summarize(split: str, record: dict, thresholds: dict) -> dict:
    data = decisions(rows(split), record, thresholds)
    results = {}
    for path in ("embedding", "lexical", "host", "all_candidates", "end_to_end"):
        selected = [
            d
            for d in data
            if d["route"] == path
            or path == "end_to_end"
            or (path == "all_candidates" and d["route"] != "host")
        ]
        key = "keep" if path == "all_candidates" else "chosen"
        results[path] = {
            arm: {
                lang: counts(
                    [
                        (d["row"].gold, d[key][arm])
                        for d in selected
                        if lang == "all" or d["row"].lang == lang
                    ]
                )
                for lang in ("all", "zh", "en")
            }
            for arm in ARMS
        }
        if path in ("embedding", "all_candidates", "end_to_end"):
            for before, after in (("frozen", "lora"), ("hard", "distilled")):
                results[path][after]["change"] = paired(
                    [
                        (d["row"].group, d[key][before], d[key][after])
                        for d in selected
                        if d["row"].gold
                    ]
                )
    return results


def decision(report: dict) -> dict:
    primary = report["test"]["embedding"]["lora"]["change"]["delta"]
    wrong = sum(report[split]["embedding"]["lora"]["all"]["wrong"] for split in ("test", "stress"))
    return {
        "recall_delta": primary,
        "routed_wrong": wrong,
        "passes": primary is not None and primary >= 0.05 and wrong == 0,
    }


def recompute(obj: dict) -> dict:
    from scripts.refund_data import audit

    if obj["data"] != audit():
        raise ValueError("changed corpus")
    dev = [r for r in rows("dev") if r.route()[0] != "host"]
    if set(obj["calibration"]) != {r.key for r in dev}:
        raise ValueError("calibration rows changed")
    thresholds = {
        arm: calibrate([obj["calibration"][r.key][arm] for r in dev], [r.gold for r in dev])
        for arm in ARMS
    }
    if thresholds != obj["thresholds"]:
        raise ValueError("thresholds differ from calibration")
    for split in ("test", "stress"):
        candidates = [r for r in rows(split) if r.route()[0] != "host"]
        lengths = obj["lengths"][split]
        if set(lengths) != {r.key for r in candidates}:
            raise ValueError("unexpected encoder calls")
        for key, n in lengths.items():
            pair = obj["scores"][split][key]
            if (
                type(n) is not int
                or not 0 <= n <= 128
                or any((pair[k] is None) != (n == 0) for k in ("frozen", "lora"))
            ):
                raise ValueError("token count and predictions disagree")
    report = {s: summarize(s, obj["scores"][s], thresholds) for s in ("test", "stress")}
    return {"summary": report, "gate": decision(report)}


def verify(obj: dict, lock: dict) -> dict:
    report = lock["training"]
    if (
        obj["schema"] != "llmguard.refund.v1"
        or lock["schema"] != obj["schema"]
        or lock["data"] != obj["data"]
        or report["thresholds"] != obj["thresholds"]
        or obj["artifacts"] != {k: report[k] for k in ("heads", "adapter", "revision")}
    ):
        raise ValueError("manifest mismatch")
    verified = recompute(obj)
    if any(obj[k] != v for k, v in verified.items()):
        raise ValueError("metrics differ")
    return verified


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path, default=Path("evidence/refund-pilot.json"))
    p.add_argument("--lock", type=Path, default=Path("evidence/refund-lock.json"))
    args = p.parse_args()
    obj = json.loads(args.path.read_text(encoding="utf8"))
    verified = verify(obj, json.loads(args.lock.read_text(encoding="utf8")))
    for split, metrics in verified["summary"].items():
        for arm in ARMS:
            print(
                split,
                arm,
                "routed",
                metrics["embedding"][arm]["all"],
                "full",
                metrics["end_to_end"][arm]["all"],
            )
    print("Verified", verified["gate"])
