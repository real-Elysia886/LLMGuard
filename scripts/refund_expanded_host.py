"""Study 19 extension. Simulated faults, deterministic interleavings and measured overlaps."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import refund_focus_data as fresh
from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_dialogue_race import MODES, validate
from scripts.refund_dual import DualAgent
from scripts.refund_dual_eval import OUTPUT
from scripts.refund_focus_host import Sample
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER
from scripts.refund_q8 import arguments
from scripts.refund_sequence_host import CORRUPT, corrupt_head, failed, late
from scripts.refund_sequence_race import overlap, validate_cache
from scripts.refund_sequence_replay import body
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_host import ERRORS
from scripts.refund_token_replay import callbacks
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

RACE = FOLDER / "expanded-race.json.gz"
CACHE = (
    "remove",
    "restore",
    "conflict",
    "other_order",
    "same_version_change",
    "different_revision",
    "replaced",
)
ALL = (*MODES, *CACHE)
POST = tuple("after_" + m for m in ALL) + tuple("write_" + m for m in MODES)
HEADS = (*CORRUPT, "list_readouts", "null_head", "null_readouts")
KEYS = ("FCZ001-4", "FCE003-4")


def selected():
    records = unpack(OUTPUT)["records"]
    samples = {
        r.key: Sample(r, records[r.key], fresh, DualAgent) for r in fresh.cases() if r.key in KEYS
    }
    require(
        samples.keys() == set(KEYS)
        and all(
            s.record["dual"]["expanded"] and s.record["action"] == "ask" and s.row.gold
            for s in samples.values()
        ),
        "expanded samples",
    )
    return samples


def refresh(book, item, mode):
    order = item.order
    entry = item.listing()
    if mode == "other_order":
        other = next(s for s in fresh.services() if s.order != order)
        require(book.get(other.order, other.title).status == "ready", "unready control")
        book.refresh(other.order, ())
        require(book.get(other.order, other.title).status == "absent", "unchanged control")
    elif mode in ("remove", "restore"):
        book.refresh(order, ())
        if mode == "restore":
            book.refresh(order, (entry,))
    elif mode == "conflict":
        book.refresh(order, (entry, entry))
    else:
        updates: dict[str, dict] = {
            "same_version_change": dict(parts=(item.second,)),
            "different_revision": dict(revision=2),
            "replaced": dict(parts=("外壳" if item.lang == "zh" else "cover",)),
        }
        book.refresh(order, (replace(entry, **updates[mode]),))


def retry(path, sample):
    agent = sample.agent(True)
    r, rec = sample.row, sample.record
    with CooperativeLedger(path) as db, CooperativeLedger(path) as other:
        setup(db, r, "fresh")
        before = db.snapshot(r.order)
        missing = agent.observe(db, "A", r.message, unexpected, None, ask=True)
        require(
            missing["calls"] == 0
            and missing["action"] == "review"
            and other.snapshot(r.order) == before,
            "missing reader",
        )
        d = agent.observe(db, "A", r.message, *callbacks(r, rec, rec["tokens"]), ask=True)
        require(digest(d) == digest(dict(body(rec), question="intent")), "unverified form")
        for conn in (other, db):
            again = agent.observe(conn, "A", r.message, unexpected, unexpected, ask=True)
            require(
                again["action"] == "discard" and again["calls"] == 0 and conn.counts() == (2, 0),
                "duplicate form",
            )
        return check_audit(other, r)


def faults(samples):
    totals = dict(inference=0, readouts=0, interleavings=0, retries=0, unavailable=0)
    with TemporaryDirectory() as tmp:
        for key, sample in samples.items():
            for mode in ERRORS[1:]:
                failed(sample, mode)
                totals["inference"] += 1
            for mode in HEADS:
                corrupt_head(sample, mode)
                totals["readouts"] += 1
            for at in POST:
                late(Path(tmp) / (key + at + ".db"), sample, at, refresh_inventory=refresh)
                totals["interleavings"] += 1
            retry(Path(tmp) / (key + ".db"), sample)
            totals["retries"] += 2
            totals["unavailable"] += 1
    return totals


def verify(samples, data):
    runtime(data["runtime"])
    require(
        data["runtime"]["batch_threads"] == 2
        and data["runtime"]["pooling"] == "none"
        and data["source"] == sha(OUTPUT)
        and data["runs"].keys() == samples.keys(),
        "wrong source",
    )
    for key, sample in samples.items():
        runs = data["runs"][key]
        require(runs.keys() == set(ALL), "incomplete overlaps")
        for mode, row in runs.items():
            if mode in MODES:
                validate(sample.row, row, sample.record, mode)
            else:
                validate_cache(sample, mode, row, refresh_inventory=refresh)
    return len(ALL) * len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--output", type=Path, default=RACE)
    args = parser.parse_args()
    samples = selected()
    print("simulated", faults(samples), flush=True)
    if args.measure:
        require(not args.output.exists(), "new output required")
        with TemporaryDirectory() as tmp, encoder(args.cpu, args.base, args.server) as enc:
            runs = {
                k: {
                    m: overlap(Path(tmp) / (k + m + ".db"), enc, s, m, refresh_inventory=refresh)
                    for m in ALL
                }
                for k, s in samples.items()
            }
        data = dict(runtime=enc.stats, source=sha(OUTPUT), runs=runs)
        compress(args.output, data)
        require(digest(unpack(args.output)) == digest(data), "storage drift")
    print("measured overlaps", verify(samples, unpack(args.output)))


if __name__ == "__main__":
    main()
