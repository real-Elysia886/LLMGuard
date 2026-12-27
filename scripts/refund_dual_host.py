"""Run the frozen host, failure and stale-read checks with the dual route."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_eval import one
from scripts.refund_dual import DualAgent
from scripts.refund_focus_host import corrupt_head, failed, late, missing, selected
from scripts.refund_history_check import setup
from scripts.refund_intent_data import digest
from scripts.refund_sequence_host import CORRUPT, POST
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_replay import callbacks
from scripts.refund_transfer_check import unpack

OUTPUT = Path("evidence/sequence/focus-dual-host.json.gz")


def samples():
    return {key: replace(sample, agent_type=DualAgent) for key, sample in selected().items()}


def run():
    result = {}
    with TemporaryDirectory() as temp:
        for key, sample in samples().items():
            with CooperativeLedger() as db:
                setup(db, sample.row, "fresh")
                baseline = one(
                    sample.agent(True),
                    sample.row,
                    sample.record["tokens"],
                    *callbacks(sample.row, sample.record, sample.record["tokens"]),
                )
            baseline["vector"] = sample.record["vector"]
            race_sample = replace(sample, record=baseline)
            result[key] = dict(
                inference={
                    name: missing(sample) if name == "missing" else failed(sample, name)
                    for name in ("missing", "timeout", "empty")
                },
                readouts={name: corrupt_head(sample, name) for name in CORRUPT},
                races={
                    name: late(Path(temp) / (key + "-" + name + ".db"), race_sample, name)
                    for name in POST
                },
            )
    return dict(schema="llmguard.dual.host.v1", cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run()
    if args.save:
        require(not args.output.exists(), "fresh dual host output required")
        compress(args.output, result)
    if args.output.exists():
        require(digest(unpack(args.output)) == digest(result), "dual host drift")
    print(
        {
            key: {kind: len(value) for kind, value in row.items()}
            for key, row in result["cases"].items()
        }
    )


if __name__ == "__main__":
    main()
