"""Evaluate the dual host on the frozen fresh-suite messages.

The existing focus trial remains immutable.  This evaluator reuses its recorded
vectors whenever the input is identical and makes a new Q8 read only for the
previously held incomplete requests that the dual host can now expand.  This
keeps the comparison paired while making every new model read auditable.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from scripts.refund_cooperation_eval import one
from scripts.refund_dual import DualAgent
from scripts.refund_focus_eval import archive, path, suite
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_replay import callbacks
from scripts.refund_token_runtime import encoder, pack
from scripts.refund_transfer_check import unpack

OUTPUT = path("fresh", "dual")


def run(args):
    rows, data = suite("fresh")
    plan, raw = archive("fresh", rows)
    records = {r.key: raw["records"]["focus/" + r.key] for r in rows}
    lengths = {r.key: plan["bindings"][r.key][0] for r in rows}
    agent = DualAgent(
        Origin.CUSTOMER,
        catalog=data.catalog(),
        book=data.book(),
        offline=True,
    )
    live = []
    output = {}

    def run_one(r, rec, tokenize, infer):
        value = one(agent, r, lengths[r.key], tokenize, infer)
        return value

    # The Q8 server is opened only when the new expansion path is exercised.
    with encoder(args.cpu, args.base, args.server) as enc:
        for i, r in enumerate(rows, 1):
            rec = records[r.key]
            if "sequence" in rec:
                tokenize, infer = callbacks(r, rec, lengths[r.key])
                value = run_one(r, rec, tokenize, infer)
            else:
                values = []

                def tokenize(text, row=r, reader=enc):
                    require(text == row.text, "changed message")
                    return reader.tokens(text)

                def infer(ids, bucket=values, reader=enc):
                    value = reader.embed(ids)
                    bucket.append(value)
                    return value

                start = time.perf_counter_ns()
                value = run_one(r, rec, tokenize, infer)
                # A no-call held case is intentionally kept without a vector.
                if values:
                    require(value["calls"] == 1 and len(values) == 1, "new call count")
                    value["vector"] = pack(values[0].last)
                    live.append(r.key)
                value["ms"] = round((time.perf_counter_ns() - start) / 1e6, 4)
            output[r.key] = value
            if i % 200 == 0:
                print(i, len(rows), "new reads", len(live), flush=True)
    require(len(output) == len(rows), "missing dual records")
    require(all(d["calls"] <= 1 for d in output.values()), "repeat model read")
    stats = Counter(
        f"{'positive' if r.gold else 'negative'}:{output[r.key]['action']}" for r in rows
    )
    result = dict(
        schema="llmguard.dual.trial.v1",
        source=path("fresh", "lock").name,
        rows=len(rows),
        new_reads=live,
        records=output,
        counts=dict(stats),
    )
    if args.save:
        require(not args.output.exists(), "fresh dual output required")
        compress(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args)
    if args.save:
        result = unpack(args.output)
    print(result["counts"], "new reads", len(result["new_reads"]), flush=True)
    require(digest(result) == digest(unpack(args.output)), "dual output drift")


if __name__ == "__main__":
    main()
