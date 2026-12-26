"""Post-trial diagnostic on all fresh masked messages, with no candidate or tool interface."""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_agent_data import fresh
from scripts.refund_agent_eval import MANIFEST, RESULT, inputs
from scripts.refund_deploy import FROZEN, latency
from scripts.refund_eval import read, write
from scripts.refund_metrics import counts
from scripts.refund_q8 import arguments, predict, runtime

ISOLATION = Path("evidence/refund-agent-isolation.json")
REPEATED = Path("evidence/refund-agent-isolation-repeat.json")


def summarize(record):
    stats = record["runtime"]
    plan = read(MANIFEST)
    reference = read(FROZEN)["runtime"]
    items = fresh()
    isolated = record["scores"]
    live = read(RESULT)["live"]["v3"]
    threshold = plan["screen"]["teacher"]
    if (
        record["trial"] != sha(RESULT)
        or stats["threads"] != 2
        or stats["minimum_available_mib"] < 1024
        or any(stats[k] != reference[k] for k in ("server", "tokenizers"))
        or set(isolated) != {r.key for r in items}
    ):
        raise ValueError("unexpected isolated experiment")
    predictions = {}
    for row in items:
        key = row.key
        value = isolated[key]
        if (
            set(value) != {"teacher", "tokens", "ms"}
            or type(value["teacher"]) is not float
            or not math.isfinite(value["teacher"])
            or type(value["tokens"]) is not int
            or type(value["ms"]) not in (int, float)
            or not math.isfinite(value["ms"])
            or value["ms"] <= 0
            or value["tokens"] != plan["lengths"][key]
            or (live[key]["calls"] and abs(live[key]["teacher"] - value["teacher"]) > 1e-5)
        ):
            raise ValueError(f"changed isolated score {key}")
        predictions[key] = value["teacher"] >= threshold
    wrong = [r.key for r in items if not r.gold and predictions[r.key]]
    missed = [r.key for r in items if r.gold and not live[r.key]["keep"] and predictions[r.key]]
    return dict(
        **counts([(r.gold, predictions[r.key]) for r in items]),
        wrong_ids=wrong,
        blocked_by_path=dict(Counter(live[key]["path"] for key in wrong if not live[key]["keep"])),
        missed_positive_ids=missed,
        missed_by_path=dict(Counter(live[key]["path"] for key in missed)),
        live_negative_calls=sum(live[r.key]["calls"] for r in items if not r.gold),
        common_calls=sum(live[r.key]["calls"] for r in items),
        tokens=sum(t["tokens"] for t in isolated.values()),
        latency=latency([t["ms"] for t in isolated.values()]),
    )


def measure(cpu, base, server, output):
    if output.exists():
        raise FileExistsError("choose an unused diagnostic file")
    _, ref, lengths, _ = inputs(MANIFEST)
    fit = cpu / "fit.json"
    if sha(fit) != ref["fit"] or sha(server) != ref["runtime"]["server"]:
        raise ValueError("changed Q8 head or server")
    head = read(fit)["head"]
    scores = {}
    with runtime(cpu, base, server, ref["build"]["gguf"]) as encoder:
        for row in fresh():
            start = time.perf_counter_ns()
            ids = encoder.tokens(row.text)
            if len(ids) != lengths[row.key]:
                raise ValueError("unexpected input length")
            scores[row.key] = dict(
                teacher=predict(encoder.embed(ids), head),
                tokens=len(ids),
                ms=round((time.perf_counter_ns() - start) / 1e6, 4),
            )
        result = dict(trial=sha(RESULT), runtime=encoder.stats, scores=scores)
    write(output, dict(result, summary=summarize(result)))


def verify(path=ISOLATION):
    record = parse(path.read_text(encoding="utf8"))
    checked = summarize(record)
    if checked != record["summary"]:
        raise ValueError("isolated Q8 diagnostic mismatch")
    return checked


def compare(first=ISOLATION, second=REPEATED):
    summary = verify(first)
    verify(second)
    a, b = read(first)["scores"], read(second)["scores"]
    for key, record in a.items():
        if any(record[k] != b[key][k] for k in ("teacher", "tokens")):
            raise ValueError(f"isolated Q8 rerun differs for {key}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--output", type=Path, default=ISOLATION)
    arguments(p)
    args = p.parse_args()
    if args.measure:
        measure(args.cpu, args.base, args.server, args.output)
    print("Verified isolated Q8 diagnostic", verify(args.output))
