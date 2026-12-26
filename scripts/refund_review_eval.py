"""Run the locked ablation and an independent, demand-driven pass on the same GPU."""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

from scripts.qwen_base import BASE
from scripts.refund_data import FOLLOWUP, rows
from scripts.refund_eval import OUT, install, read, write
from scripts.refund_infer import callback, predict, preview
from scripts.refund_review import EDITED, LOCK, REPORT, freeze, review, verify
from scripts.refund_student import score


def on_demand(model, heads, guard, items):
    encode = callback(model, heads["lora"])
    kept, encoded = [], []
    total = 0
    ms = []
    for item in items:
        start = time.perf_counter_ns()
        result = preview(item.message, heads["distilled"], guard, encode)
        ms.append((time.perf_counter_ns() - start) / 1e6)
        if result["keep"]:
            kept.append(item.key)
        if result["calls"]:
            encoded.append(item.key)
            total += result["tokens"]
    return (
        dict(calls=len(encoded), tokens=total, kept=kept, encoded=encoded),
        dict(
            n=len(ms),
            p50_ms=round(statistics.median(ms), 4),
            p95_ms=round(sorted(ms)[math.ceil(0.95 * len(ms)) - 1], 4),
        ),
    )


def evaluate(pilot, edited, lock_path, base, output):
    if output.exists():
        raise FileExistsError("choose an unused path")
    lock = read(lock_path)
    if lock != freeze(pilot, edited):
        raise ValueError("mismatched inputs")
    from scripts.refund_encoder import Budget, Encoder

    budget = Budget()
    model = Encoder(base, budget)
    checks = {"frozen": model.check()}
    heads = {"pilot": read(pilot / "heads.json"), "edited": read(edited / "heads.json")}
    scores, tokens = {}, {}
    for split in FOLLOWUP:
        scores[split] = {}
        for row in rows(split):
            scores[split][row.key] = {}
            if row.route()[0] == "host":
                continue
            tokens[row.key] = model.tokens(row.text)
            scores[split][row.key] = dict(
                tokens=len(tokens[row.key]),
                pilot={"distilled": score(heads["pilot"]["distilled"], row.text)},
                edited={
                    name: score(heads["edited"][name], row.text) for name in ("hard", "distilled")
                },
            )
    for name, folder in (("frozen", None), ("pilot", pilot), ("edited", edited)):
        group, key = ("edited", "frozen") if folder is None else (name, "lora")
        if folder is not None:
            install(model, folder / "adapter.safetensors")
            checks[name] = model.check()
        for batch in scores.values():
            for k, obj in batch.items():
                if obj:
                    ids = tokens[k]
                    obj[group][key] = predict(model, ids, heads[group][key]) if ids else None
        print(name, budget.report(), flush=True)
    live, times = {}, {}
    for split in FOLLOWUP:
        live[split], times[split] = on_demand(
            model, heads["edited"], lock["runs"]["edited"]["screen"], rows(split)
        )
    report = dict(scores=scores, live=live, latency=times, checks=checks, budget=budget.report())
    report.update(review(lock, scores))
    write(output, report)
    verify(lock, report)
    print(report["gate"], times, report["budget"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=OUT)
    parser.add_argument("--edited", type=Path, default=EDITED)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    evaluate(args.pilot, args.edited, args.lock, args.base, args.output)
