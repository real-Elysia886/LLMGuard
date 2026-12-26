"""Run both real policies independently, alternating order and retaining partial runs."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation_eval import one
from scripts.refund_dialogue import DialogueAgent
from scripts.refund_eval import read
from scripts.refund_handoff import HandoffAgent, Origin
from scripts.refund_handoff_data import LOCK, TRIAL, default_raw, freeze, groups, prepare, verified
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer_eval import resume

LIVE = ("joint", "customer")


def measured(enc, agent, r, n, stream, entry):
    values = []
    errors = []

    def infer(ids):
        try:
            v = enc.embed(ids)
        except Exception as exc:
            errors.append(type(exc).__name__)
            if str(exc).startswith("resource stop at "):
                errors.append(str(exc))
            raise RuntimeError("interrupted encoder") from exc
        values.append(v)
        return v

    rec = one(agent, r, n, enc.tokens, infer)
    if rec["reason"] == "model_failure":
        print(json.dumps(dict(entry, interrupted=rec, errors=errors)), file=stream, flush=True)
        raise RuntimeError("interrupted " + entry["key"])
    require(len(values) == rec["calls"] <= 1, "call count")
    if values:
        rec["vector"] = base64.b64encode(PACK.pack(*values[0])).decode()
    print(json.dumps(dict(entry, record=rec), allow_nan=False), file=stream, flush=True)
    return rec


def measure(a):
    require(not a.output.exists(), "new output required")
    plan = verified()
    agents = dict(joint=DialogueAgent(), customer=HandoffAgent(Origin.CUSTOMER))
    stamp = sha(LOCK)
    path = a.journal or a.output.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    records, interruptions, runs = resume(path, stamp)
    expected = {arm + "/" + k for arm in LIVE for k in plan["lengths"]}
    require(set(records) <= expected, "different journal")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, binary),
        path.open("a", encoding="utf8") as stream,
    ):
        require(binary == read(BINARY)["head"], "deployment head")
        for name, rows in groups().items():
            for i, r in enumerate(rows):
                for arm in LIVE if i % 2 == 0 else reversed(LIVE):
                    key = arm + "/" + r.key
                    if key not in records:
                        entry = dict(plan=stamp, key=key, run=run, runtime=enc.stats)
                        records[key] = measured(
                            enc, agents[arm], r, plan["lengths"][r.key], stream, entry
                        )
                        runs[run] = enc.stats
            print(
                name,
                len(rows),
                [sum(records[arm + "/" + r.key]["calls"] for r in rows) for arm in LIVE],
                flush=True,
            )
    require(set(records) == expected, "coverage")
    live = {arm: {k: records[arm + "/" + k] for k in plan["lengths"]} for arm in LIVE}
    compress(a.output, dict(plan=stamp, live=live, runs=runs, interruptions=interruptions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("prepare", "freeze", "measure", "check"))
    p.add_argument("--raw", type=Path)
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--journal", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.raw or default_raw())
    elif a.action == "freeze":
        freeze(a.base)
    elif a.action == "measure":
        measure(a)
    else:
        print(verified()["groups"])
