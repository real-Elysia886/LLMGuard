"""Exercise every proposed action and every withheld recommendation on fresh ledgers."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_host import record, scenarios, verify_race
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_speaker_eval import HOST, LOCK, RACE, TRIAL, groups
from scripts.refund_transfer_check import unpack

KEYS = ("ACZ002-0", "ACE003-0", "ACZ002-6", "ACE003-6")


def source():
    trial = unpack(TRIAL)
    require(trial["plan"] == sha(LOCK), "host plan")
    return (
        SpeakerAgent(Origin.CUSTOMER),
        {r.key: r for part in groups().values() for r in part},
        trial["records"],
        read(LOCK)["lengths"],
    )


def verify(path=HOST, *, write=False):
    config = source()
    agent, cases, records, lengths = config
    doc = scenarios(config, TRIAL)
    held = {}
    for key, r in cases.items():
        if key in doc["items"]:
            continue
        rec = records[key]
        with CooperativeLedger() as db:
            setup(db, r, "fresh")
            before = db.snapshot(r.order)
            outcome = agent.observe(db, "A", r.message, *inputs(r, rec, lengths[key]), ask=True)
            require(
                digest(outcome)
                == digest({k: v for k, v in rec.items() if k not in ("vector", "ms")})
                and outcome["action"] in ("stop", "review", "discard")
                and db.snapshot(r.order) == before
                and db.counts() == (1, 0),
                "unexpected tool or form",
            )
            held[key] = check_audit(db, r)
    doc["held"] = held
    doc["summary"]["held"] = len(held)
    require(set(doc["items"]) | set(held) == set(cases), "coverage")
    if write:
        compress(path, doc)
    require(digest(doc) == digest(unpack(path)), "evidence drift")
    return doc["summary"]


def race(path=RACE):
    return verify_race(path, source(), TRIAL, KEYS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--save", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--path", type=Path, default=RACE)
    p.add_argument("--host", type=Path, default=HOST)
    a = p.parse_args()
    if a.measure:
        record(a, source(), TRIAL, KEYS)
    print(race(a.path), flush=True)
    print(verify(a.host, write=a.save))
