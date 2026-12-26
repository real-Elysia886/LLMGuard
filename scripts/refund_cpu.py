"""Time the int8 student on one CPU thread. No CUDA, model files or NumPy required."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from llmguard.utterance import mask, normalize, unpack
from scripts.refund_data import rows
from scripts.refund_eval import LOCK, OUT, manifest, read, write
from scripts.refund_student import score


def bench(root: Path, lock: Path, cycles: int) -> dict:
    snapshot = read(lock)
    if manifest(root) != snapshot or cycles < 1:
        raise ValueError("wrong artifacts or cycles")
    heads = read(root / "heads.json")
    items = [r for r in rows("test") if r.route()[0] != "host"]
    result = {}
    for name in ("hard", "distilled"):
        payload = json.dumps(
            {"head": heads[name], "cutoff": snapshot["training"]["thresholds"][name]},
            separators=(",", ":"),
        ).encode()
        unpack.cache_clear()
        start = time.perf_counter_ns()
        data = json.loads(payload)
        head = data["head"]
        cutoff = data["cutoff"]

        def keep(message, head=head, cutoff=cutoff):
            return score(head, mask(normalize(message))) >= cutoff

        keep(items[0].message)
        first = (time.perf_counter_ns() - start) / 1e6
        for item in items:
            keep(item.message)
        latencies = []
        accepted = 0
        for _ in range(cycles):
            for item in items:
                start = time.perf_counter_ns()
                answer = keep(item.message)
                latencies.append((time.perf_counter_ns() - start) / 1e6)
                accepted += int(answer)
        p95 = sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]
        result[name] = dict(
            serialized_bytes=len(payload),
            messages=len(items),
            calls=len(latencies),
            cycles=cycles,
            accepted=accepted,
            parse_and_first_ms=round(first, 6),
            p50_ms=round(statistics.median(latencies), 6),
            p95_ms=round(p95, 6),
            passes=len(payload) <= 1024**2 and p95 <= 10.0,
        )
    return {"heads_sha256": snapshot["training"]["heads"], "cpu": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=OUT)
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--cycles", type=int, default=30)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = bench(args.run, args.lock, args.cycles)
    if args.output:
        write(args.output, report)
    print(json.dumps(report, indent=2))
