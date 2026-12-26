"""Compare eager and lazy model startup with identical, fresh Python processes."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from llmguard.agent import plan_request
from llmguard.cli import _planner_engine
from llmguard.dialogue import live_text
from llmguard.probe import WEIGHT_ID, get_readout
from llmguard.provenance import file_sha256
from llmguard.providers import DeferredProvider, SingleCall
from llmguard.serde import dump, write

CASES = {"clear": "订单 R601 请退我 60 元。", "context": "R601 送来的伞撑不开。麻烦退回 60 元。"}


def trial(cfg):
    gate = get_readout("intent-hybrid")
    started = time.perf_counter()
    with _planner_engine(
        "hybrid", "offline", None, None, cfg.server, cfg.weights, cfg.threads, lazy=cfg.lazy
    ) as provider:
        boot = round((time.perf_counter() - started) * 1000, 2)
        meter = SingleCall(provider)
        draft = plan_request(live_text(CASES[cfg.case], "hybrid"), meter, readout=gate)
        load = provider.startup_ms if isinstance(provider, DeferredProvider) else boot
        if draft.reason == "provider_error" or (meter.ms is not None) != (cfg.case == "context"):
            raise ValueError("unexpected inference route")
        return dict(
            case=cfg.case,
            lazy=cfg.lazy,
            action=draft.document(),
            startup_ms=load,
            request_ms=round(meter.ms - ((load or 0) if cfg.lazy else 0), 2)
            if meter.ms is not None
            else None,
            tokens=meter.usage,
            route=gate.route,
        )


def measure(cfg):
    if file_sha256(cfg.weights) != WEIGHT_ID:
        raise ValueError("expected pinned Qwen2.5 0.5B")
    rows = []
    for i in range(cfg.repeats):
        for case in CASES:
            for lazy in (bool(i % 2), not bool(i % 2)):
                command = [
                    sys.executable,
                    "-m",
                    "scripts.measure_startup",
                    "--case",
                    case,
                    "--server",
                    str(cfg.server),
                    "--weights",
                    str(cfg.weights),
                    "--threads",
                    str(cfg.threads),
                ]
                if lazy:
                    command.append("--lazy")
                start = time.perf_counter()
                item = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    encoding="utf8",
                    env=os.environ | {"PYTHONUTF8": "1"},
                )
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                row = json.loads(item.stdout)
                if any(r["case"] == case and r["action"] != row["action"] for r in rows):
                    raise ValueError("proposal changed during timing")
                rows.append(row | {"process_ms": elapsed})
    medians = {}
    for case in CASES:
        for lazy in (False, True):
            matches = [r for r in rows if r["case"] == case and r["lazy"] == lazy]
            medians[case + ("-lazy" if lazy else "-eager")] = {
                k: statistics.median(vals)
                if (vals := [r[k] for r in matches if r[k] is not None])
                else None
                for k in ("process_ms", "startup_ms", "request_ms")
            }
    data = dict(
        schema="llmguard.startup.v1",
        python=platform.python_version(),
        platform=platform.system(),
        threads=cfg.threads,
        weights=WEIGHT_ID,
        server=file_sha256(cfg.server),
        cases=CASES,
        rows=rows,
        median=medians,
    )
    if cfg.output:
        write(cfg.output, dump(data))
    print(dump(medians))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--repeats", type=int, choices=range(1, 31), default=5)
    p.add_argument("--output", type=Path)
    p.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    p.add_argument("--lazy", action="store_true", help=argparse.SUPPRESS)
    cfg = p.parse_args()
    if cfg.case:
        print(dump(trial(cfg)))
    else:
        measure(cfg)
