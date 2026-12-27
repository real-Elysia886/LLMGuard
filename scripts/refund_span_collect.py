"""Low-memory alternative for collecting the locked run. Validation and packing outside inference."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_eval import read
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_span_eval import LIVE, LOCK, TRIAL, agents, order, verified
from scripts.refund_transfer_eval import resume


def prefix(path, stamp, sequence):
    if not path.exists():
        return 0, 0
    count = 0
    runs = set()
    with path.open(encoding="utf8") as f:
        for line in f:
            item = parse(line)
            require(
                count < len(sequence) and item["plan"] == stamp and item["key"] == sequence[count],
                "incompatible entry",
            )
            if "interrupted" in item:
                continue
            require(type(item.get("record")) is dict, "bad journal entry")
            count += 1
            runs.add(item["run"])
    return count, len(runs)


def headroom(start_mib, timeout):
    """Wait only between measurements, never change either resource limit."""
    import psutil

    deadline = time.monotonic() + timeout
    require(timeout >= 0, "negative wait")
    while timeout:
        free = psutil.virtual_memory().available // (1024**2)
        if free >= start_mib:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"waiting for {start_mib} MiB, {free} available")
        time.sleep(2)


def stream(a):
    require(not a.output.exists(), "choose a fresh path")
    stamp = sha(LOCK)
    subprocess.run(
        [sys.executable, "-m", "scripts.refund_span_eval", "check"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    require(sha(LOCK) == stamp, "changed plan")
    plan = read(LOCK)
    seq = [arm + "/" + r.key for _, arm, r in order()]
    path = a.journal
    path.parent.mkdir(parents=True, exist_ok=True)
    count, run = prefix(path, stamp, seq)
    if count < len(seq):
        headroom(1950, a.wait)
        with (
            encoder_for(a.cpu, a.base, a.server) as (enc, binary),
            path.open("a", encoding="utf8") as stream,
        ):
            require(binary == read(BINARY)["head"], "deployment mismatch")
            instances = agents()
            current = None
            for i, (name, arm, r) in enumerate(order()):
                if i < count:
                    continue
                if current != name:
                    current = name
                    print(i, "/", len(seq), name, flush=True)
                key = arm + "/" + r.key
                require(key == seq[i], "sequence changed")
                entry = dict(plan=stamp, key=key, run=str(run + 1), runtime=enc.stats)
                headroom(1088, a.wait)
                measured(enc, instances[arm], r, plan["lengths"][r.key], stream, entry)
        del enc, instances
    require(sha(LOCK) == stamp and verified() == plan, "changed collection")
    records, interruptions, runs = resume(path, stamp)
    require(list(records) == seq, "coverage")
    live = {k: {i: records[k + "/" + i] for i in plan["lengths"]} for k in LIVE}
    compress(
        a.output,
        dict(plan=stamp, sequence=digest(seq), runs=runs, interruptions=interruptions, live=live),
    )
    print(len(records), "decisions", len(interruptions), "interruptions", sha(a.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--journal", type=Path, default=Path("reports/span-live.jsonl"))
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument(
        "--wait",
        type=int,
        default=0,
        help="maximum seconds to wait for memory between rows or before startup",
    )
    stream(p.parse_args())
