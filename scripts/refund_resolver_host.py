"""Replay both measured arms, including the consequences of simulated bad approvals."""

from __future__ import annotations

import argparse
from pathlib import Path

from llmguard.agent import execute
from llmguard.guard import Order, Proposal, Ticket
from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_host import record, scenarios, verify_race
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver import Resolver
from scripts.refund_resolver_eval import HOST, LIVE, LOCK, RACE, TRIAL, groups
from scripts.refund_shift_eval import compress, require
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_transfer_check import unpack

KEYS = ("RVZ001-0", "RVE001-0", "RVZ002-9", "RVE013-9")


def source(arm="ninth"):
    doc = unpack(TRIAL)
    require(arm in LIVE and doc["plan"] == sha(LOCK), "host plan")
    cls = Resolver if arm == "ninth" else SpeakerAgent
    return (
        cls(Origin.CUSTOMER),
        {r.key: r for rows in groups().values() for r in rows},
        doc["live"][arm],
        read(LOCK)["lengths"],
    )


def simulate(arm):
    config = source(arm)
    agent, cases, records, lengths = config
    doc = scenarios(config, TRIAL)
    held = {}
    for key, r in cases.items():
        if key in doc["items"]:
            continue
        rec = records[key]
        with CooperativeLedger() as db:
            setup(db, r, "fresh")
            start = db.snapshot(r.order)
            d = agent.observe(db, "A", r.message, *inputs(r, rec, lengths[key]), ask=True)
            require(
                digest(d) == digest({k: v for k, v in rec.items() if k not in ("ms", "vector")})
                and d["action"] in ("stop", "review", "discard")
                and db.snapshot(r.order) == start
                and db.counts() == (1, 0),
                "bad hold",
            )
            held[key] = check_audit(db, r)
    doc["held"] = held
    doc["summary"]["held"] = len(held)
    require(
        set(doc["items"]) | set(held) == set(cases) and not set(doc["items"]) & set(held),
        "coverage",
    )
    return doc


def histories():
    agent, cases, _, _ = source()
    counts = {}
    for mode, reason in (
        ("paid", "prior_refund"),
        ("open", "other_open"),
        ("withdrawn", "not_new"),
    ):
        n = 0
        for r in cases.values():
            with CooperativeLedger() as db:
                if mode == "paid":
                    # Complete the first grant before issuing the second. This
                    # host correctly forbids refunds while a sibling is open.
                    old = Ticket("S", r.order, 500)
                    db.register(old, Order(r.order, 10000))
                    db.receive("S")
                    require(
                        execute(db, "S", Proposal("refund", r.order, 500))["status"] == "approval"
                        and db.counts()[1] == 0,
                        "sibling approval",
                    )
                    db.resolve(old, 0, approve=True)
                    require(execute(db, "S")["status"] == "approved", "sibling receipt")
                    db.register(Ticket("A", r.order, r.cents))
                    db.receive("A")
                else:
                    setup(db, r, mode if mode != "withdrawn" else "fresh")
                if mode == "withdrawn":
                    db.receive("A", follow_up=True)
                start = db.snapshot(r.order)
                d = agent.observe(db, "A", r.message, unexpected, unexpected, ask=True)
                require(
                    d
                    == dict(
                        action="discard" if mode == "withdrawn" else "review",
                        reason=reason,
                        calls=0,
                        tokens=0,
                    )
                    and db.snapshot(r.order) == start,
                    "missed nonfresh state " + r.key,
                )
                check_audit(db, r, "S" if mode == "paid" else None)
                n += 1
        counts[mode] = n
    return counts


def verify(path=HOST, *, write=False):
    data = {k: simulate(k) for k in LIVE}
    data["histories"] = histories()
    if write:
        compress(path, data)
    require(digest(data) == digest(unpack(path)), "resolver host changed")
    return dict(histories=data["histories"], **{k: data[k]["summary"] for k in LIVE})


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
