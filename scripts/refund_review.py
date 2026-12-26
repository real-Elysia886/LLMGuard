"""Fixed routing ablation and CPU-only audit of two Qwen3 training runs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from scripts.refund_data import FOLLOWUP, audit, rows
from scripts.refund_eval import OUT, manifest, read, write
from scripts.refund_metrics import ARMS, calibrate, counts, paired

LOCK = Path("evidence/refund-review-lock.json")
REPORT = Path("evidence/refund-review.json")
EDITED = OUT.parent / "paired"
RUNS = ("pilot", "edited")
POLICIES = ("original", "edits", "reroute", "both", *ARMS)


def screen(cal):
    """Budget at most floor(n/4) on dev. Exclude ties spanning the boundary."""
    dev = [r for r in rows("dev") if r.route()[0] != "host"]
    if set(cal) != {r.key for r in dev}:
        raise ValueError("calibration coverage")
    margins = sorted((cal[r.key]["distilled"] for r in dev), reverse=True)
    k = len(dev) // 4
    cutoff = max(math.nextafter(margins[k], math.inf), (margins[k - 1] + margins[k]) / 2)
    selected = [r for r in dev if cal[r.key]["distilled"] >= cutoff]
    pool = selected if len({r.gold for r in selected}) == 2 else dev
    teacher = calibrate([cal[r.key]["lora"] for r in pool], [r.gold for r in pool])
    return dict(
        student=cutoff,
        teacher=teacher,
        selected=len(selected),
        positive=sum(r.gold for r in selected),
        fallback=pool is dev,
    )


def freeze(pilot, edited):
    runs = {}
    for key, directory in zip(RUNS, (pilot, edited), strict=True):
        train = manifest(directory)["training"]
        if bool(train.get("augmentation")) != (key == "edited"):
            raise ValueError("incorrect training arm")
        cal = read(directory / "calibration.json")
        runs[key] = {"training": train, "calibration": cal, "screen": screen(cal)}
    return {"schema": "llmguard.review.v1", "runs": runs, "data": audit(True)}


def passes(value, cutoff):
    return value is not None and value >= cutoff


def actions(row, scores, runs):
    """Map policy to (keep refund, number of encoder calls), preserving host decisions."""
    route, fixed = row.route()
    if route == "host":
        if scores != {}:
            raise ValueError("host must skip inference")
        return dict.fromkeys(POLICIES, (fixed, 0))
    required = {"pilot": {"lora", "distilled"}, "edited": set(ARMS)}
    if set(scores) != {"pilot", "edited", "tokens"}:
        raise ValueError("missing scores")
    n = scores["tokens"]
    if type(n) is not int or not 0 <= n <= 128:
        raise ValueError("invalid length")
    result = {}
    for name, original, rerouted in (("pilot", "original", "reroute"), ("edited", "edits", "both")):
        arm = scores[name]
        if set(arm) != required[name]:
            raise ValueError("unexpected model")
        for key, value in arm.items():
            if key in ("frozen", "lora") and not n:
                if value is not None:
                    raise ValueError("overlong example was scored")
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid score")
        t = runs[name]["training"]["thresholds"]
        result[original] = (
            (passes(arm["lora"], t["lora"]), int(n > 0)) if route == "embedding" else (fixed, 0)
        )
        guard = runs[name]["screen"]
        call = n > 0 and arm["distilled"] >= guard["student"]
        result[rerouted] = (call and passes(arm["lora"], guard["teacher"]), int(call))
    for k in ARMS:
        result[k] = (
            passes(scores["edited"][k], runs["edited"]["training"]["thresholds"][k]),
            int(n > 0 and k in ("frozen", "lora")),
        )
    return result


def summarize(split, record, runs):
    items = rows(split)
    if set(record) != {r.key for r in items}:
        raise ValueError("prediction keys changed")
    selected = {r.key: actions(r, record[r.key], runs) for r in items}
    result = {}
    for mode in POLICIES:
        totals = {}
        for lang in ("all", "zh", "en"):
            group = [r for r in items if lang == "all" or r.lang == lang]
            pairs = [(r.gold, selected[r.key][mode][0]) for r in group]
            calls = [r.key for r in group if selected[r.key][mode][1]]
            totals[lang] = {
                **counts(pairs),
                "calls": len(calls),
                "tokens": sum(record[key]["tokens"] for key in calls),
            }
        if mode in ("edits", "reroute", "both", "lora", "distilled"):
            ref = {"lora": "frozen", "distilled": "hard"}.get(mode, "original")
            totals["change"] = paired(
                [
                    (r.group, selected[r.key][ref][0], selected[r.key][mode][0])
                    for r in items
                    if r.gold
                ]
            )
        result[mode] = totals
    return result


def gate(summary):
    delta = summary["followup"]["both"]["change"]["delta"]
    wrong = sum(s["both"]["all"]["wrong"] for s in summary.values())
    calls = sum(s["both"]["all"]["calls"] - s["original"]["all"]["calls"] for s in summary.values())
    return {
        "recall_delta": delta,
        "wrong": wrong,
        "call_delta": calls,
        "passes": delta >= 0.05 and wrong == 0 and calls <= 0,
    }


def review(lock, scores):
    if lock["schema"] != "llmguard.review.v1" or lock["data"] != audit(True):
        raise ValueError("corpus mismatch")
    if set(scores) != set(FOLLOWUP) or set(lock["runs"]) != set(RUNS):
        raise ValueError("unexpected trial")
    for run in lock["runs"].values():
        cal = run["calibration"]
        if screen(cal) != run["screen"]:
            raise ValueError("changed screening rule")
        dev = [r for r in rows("dev") if r.route()[0] != "host"]
        for name in ARMS:
            cutoff = calibrate([cal[r.key][name] for r in dev], [r.gold for r in dev])
            if run["training"]["thresholds"][name] != cutoff:
                raise ValueError("calibration changed")
    result = {s: summarize(s, scores[s], lock["runs"]) for s in FOLLOWUP}
    return {"summary": result, "gate": gate(result)}


def verify(lock, report):
    checked = review(lock, report["scores"])
    if any(checked[k] != report[k] for k in checked):
        raise ValueError("summary mismatch")
    for split in FOLLOWUP:
        metrics = checked["summary"][split]["both"]["all"]
        expected = {
            r.key: actions(r, report["scores"][split][r.key], lock["runs"])["both"]
            for r in rows(split)
        }
        if report["live"][split] != {
            "calls": metrics["calls"],
            "tokens": metrics["tokens"],
            "kept": [k for k, v in expected.items() if v[0]],
            "encoded": [k for k, v in expected.items() if v[1]],
        }:
            raise ValueError("on-demand and simulated decisions differ")
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--pilot", type=Path, default=OUT)
    p.add_argument("--edited", type=Path, default=EDITED)
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    if args.freeze:
        obj = freeze(args.pilot, args.edited)
        write(args.lock, obj)
        print({k: run["screen"] for k, run in obj["runs"].items()})
    else:
        result = verify(read(args.lock), read(args.report))
        for split, modes in result["summary"].items():
            for mode, info in modes.items():
                print(split, mode, info["all"], info.get("change", ""))
        print("Verified", result["gate"])
