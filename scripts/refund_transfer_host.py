"""Replay every clarification on fresh SQLite ledgers, including any false questions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_host import FLOWS, exercise
from scripts.refund_transfer import TransferAgent
from scripts.refund_transfer_check import unpack, verify
from scripts.refund_transfer_eval import PLAN, TRIAL
from scripts.refund_transfer_testset import groups

ARCHIVE = DATA / "refund-transfer-host.json.gz"


def build(agent, cohorts, live, lengths, trial):
    items = {}
    counts = Counter()
    for name, rows in cohorts.items():
        for r in rows:
            rec = live["records"][r.key]
            if rec["action"] != "ask":
                continue
            counts[name] += 1
            items[r.key] = [exercise(r, rec, lengths[r.key], agent, c) for c in FLOWS]
    require(len(items) > 0, "no questions")
    return dict(
        trial=sha(trial),
        items=items,
        summary=dict(
            groups=dict(counts),
            questions=len(items),
            flows=len(items) * len(FLOWS),
            events=sum(len(s["audit"]["events"]) for group in items.values() for s in group),
            receipts=sum(len(s["audit"]["receipts"]) for group in items.values() for s in group),
        ),
    )


def replay(live, path=ARCHIVE, save=False):
    require(live["plan"] == sha(PLAN), "wrong source")
    result = build(TransferAgent(), groups(), live, read(PLAN)["lengths"], TRIAL)
    if save:
        compress(path, result)
    require(digest(unpack(path)) == digest(result), "second turn mismatch")
    return result["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--output", type=Path, default=ARCHIVE)
    a = p.parse_args()
    print(replay(verify()[0], a.output, a.save))
