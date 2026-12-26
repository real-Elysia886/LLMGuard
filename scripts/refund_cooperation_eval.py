"""Freeze before observing. Time the entire opt-in decision, including host checks."""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeAgent, CooperativeLedger
from scripts.refund_cooperation_data import LOCK, TRIAL, audit, freeze, groups, prepare, verified
from scripts.refund_eval import read
from scripts.refund_history_check import setup
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer_eval import resume


def one(agent, r, n, tokenize, infer):
    def encode(text):
        ids = tokenize(text)
        require(text == r.text and len(ids) == (n if n <= 128 else 0), "different input")
        return ids

    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        snapshot = db.snapshot(r.order)
        start = time.perf_counter_ns()
        d = agent.observe(db, "A", r.message, encode, infer)
        ms = round((time.perf_counter_ns() - start) / 1e6, 4)
        require(snapshot == db.snapshot(r.order) and db.counts() == (1, 0), "not read only")
        return dict(d, ms=ms)


def measure(a):
    require(not a.output.exists(), "new output required")
    plan = verified()
    agent = CooperativeAgent()
    stamp = sha(LOCK)
    path = a.journal or a.output.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    records, interruptions, runs = resume(path, stamp)
    require(set(records) <= set(plan["lengths"]), "extra journal records")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, binary),
        path.open("a", encoding="utf8") as f,
    ):
        require(binary == read(BINARY)["head"], "wrong Q8 head")
        for name, part in groups().items():
            for r in part:
                if r.key in records:
                    continue
                values = []
                errors = []

                def infer(ids, values=values, errors=errors):
                    try:
                        v = enc.embed(ids)
                    except Exception as exc:
                        errors.append(type(exc).__name__)
                        if str(exc).startswith("resource stop at "):
                            errors.append(str(exc))
                        raise RuntimeError("encoder failure") from exc
                    values.append(v)
                    return v

                rec = one(agent, r, plan["lengths"][r.key], enc.tokens, infer)
                entry = dict(plan=stamp, key=r.key, run=run, runtime=enc.stats)
                if rec["reason"] == "model_failure":
                    print(
                        json.dumps(dict(entry, interrupted=rec, errors=errors)), file=f, flush=True
                    )
                    raise RuntimeError("incomplete " + r.key)
                require(len(values) == rec["calls"] <= 1, "unexpected calls")
                if values:
                    rec["vector"] = base64.b64encode(PACK.pack(*values[0])).decode()
                if "arms" not in rec:
                    require(
                        rec["action"] == "discard"
                        and rec["reason"] in ("amount", "scope", "balance"),
                        "invalid decision",
                    )
                records[r.key] = rec
                runs[run] = enc.stats
                print(json.dumps(dict(entry, record=rec), allow_nan=False), file=f, flush=True)
            print(
                name,
                len(part),
                sum(records[r.key]["calls"] for r in part),
                enc.stats["minimum_available_mib"],
                flush=True,
            )
    require(set(records) == set(plan["lengths"]), "coverage")
    compress(a.output, dict(plan=stamp, runs=runs, interruptions=interruptions, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("prepare", "freeze", "measure", "check"))
    p.add_argument("--journal", type=Path)
    p.add_argument("--output", type=Path, default=TRIAL)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
        print(audit())
    elif a.action == "freeze":
        freeze(a.base)
    elif a.action == "measure":
        measure(a)
    else:
        print(verified()["groups"])
