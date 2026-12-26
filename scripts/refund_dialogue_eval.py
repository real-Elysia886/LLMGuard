"""Record complete sixth-round observations. Resume only with the same manifest."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation_eval import one
from scripts.refund_dialogue import DialogueAgent
from scripts.refund_dialogue_data import LOCK, TRIAL, audit, freeze, groups, prepare, verified
from scripts.refund_eval import read
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer_eval import resume


def measured(enc, agent, r, n, stamp, run, stream):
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
    row = dict(plan=stamp, key=r.key, run=run, runtime=enc.stats)
    if rec["reason"] == "model_failure":
        print(json.dumps(dict(row, interrupted=rec, errors=errors)), file=stream, flush=True)
        raise RuntimeError("interrupted " + r.key)
    require(len(values) == rec["calls"] <= 1, "unexpected calls")
    if values:
        rec["vector"] = base64.b64encode(PACK.pack(*values[0])).decode()
    if "arms" not in rec:
        require(
            rec["action"] == "discard" and rec["reason"] in ("amount", "scope", "balance"),
            "unexpected decision " + r.key,
        )
    print(json.dumps(dict(row, record=rec), allow_nan=False), file=stream, flush=True)
    return rec


def measure(a):
    require(not a.output.exists(), "new output required")
    plan = verified()
    agent = DialogueAgent()
    stamp = sha(LOCK)
    path = a.journal or a.output.with_suffix(".partial")
    path.parent.mkdir(exist_ok=True, parents=True)
    records, interruptions, runs = resume(path, stamp)
    require(set(records) <= set(plan["lengths"]), "unexpected journal")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, binary),
        path.open("a", encoding="utf8") as stream,
    ):
        require(binary == read(BINARY)["head"], "deployment head")
        for name, part in groups().items():
            for r in part:
                if r.key not in records:
                    records[r.key] = measured(
                        enc, agent, r, plan["lengths"][r.key], stamp, run, stream
                    )
                    runs[run] = enc.stats
                    if len(records) % 200 == 0:
                        print(len(records), r.key, enc.stats["minimum_available_mib"], flush=True)
            print(name, len(part), sum(records[r.key]["calls"] for r in part), flush=True)
    require(set(records) == set(plan["lengths"]), "coverage")
    compress(a.output, dict(plan=stamp, runs=runs, interruptions=interruptions, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("prepare", "freeze", "measure", "check"))
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--journal", type=Path)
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
