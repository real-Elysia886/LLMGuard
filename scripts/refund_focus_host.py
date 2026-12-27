"""Exercise SQLite authority, stale reads, hostile outputs and two-thread races on recovered cases."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from scripts.qwen_base import sha
from scripts.refund_casework import bad_grant, history
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import FORM, REVIEW, exercise, unexpected
from scripts.refund_dialogue_race import MODES, validate
from scripts.refund_focus import FocusAgent
from scripts.refund_focus_eval import NEW, archive, path, suite
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_sequence_host import CORRUPT, POST, corrupt_head, failed, late
from scripts.refund_sequence_race import overlap, validate_cache
from scripts.refund_sequence_replay import body
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_host import CACHE_MODES, ERRORS, Replay
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_replay import callbacks
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

HOST = FOLDER / "focus-host.json.gz"
RACE = FOLDER / "focus-race.json.gz"


@dataclass(frozen=True)
class Sample:
    row: Case
    record: dict
    data: ModuleType
    agent_type: type = FocusAgent

    def agent(self, offline=False):
        return self.agent_type(
            Origin.CUSTOMER, catalog=self.data.catalog(), book=self.data.book(), offline=offline
        )

    def item(self):
        return next(s for s in self.data.services() if s.order == self.row.order)


def selected():
    # The historical holds are from the same locked Agent, including both languages.
    # Their order IDs match the historical cache mutation fixtures.
    rows, data = suite("held")
    _, raw = archive("held", rows)
    samples = {}
    for r in rows:
        rec = raw["records"][NEW + "/" + r.key]
        if r.gold and rec["reason"] == "focus_request" and r.lang not in samples:
            samples[r.lang] = Sample(r, rec, data)
    require(set(samples) == {"zh", "en"}, "bilingual recovery missing")
    return samples


def missing(sample):
    r = sample.row
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        before = db.snapshot(r.order)
        d = sample.agent().observe(db, "A", r.message, unexpected, None, ask=True)
        require(
            d["action"] == "review"
            and d["calls"] == 0
            and d["focus"]["veto"] == "unavailable"
            and db.snapshot(r.order) == before,
            "model unavailable",
        )
        return dict(result=d, audit=check_audit(db, r))


def failures():
    result = {}
    with TemporaryDirectory() as temp:
        for sample in selected().values():
            key = sample.row.key
            result[key] = dict(
                inference={
                    k: missing(sample) if k == "missing" else failed(sample, k) for k in ERRORS
                },
                readouts={k: corrupt_head(sample, k) for k in CORRUPT},
                races={k: late(Path(temp) / (key + "-" + k + ".db"), sample, k) for k in POST},
            )
    return result


def simulate(name):
    rows, data = suite(name)
    plan, raw = archive(name, rows)
    records = {r.key: raw["records"][NEW + "/" + r.key] for r in rows}
    lengths = {r.key: plan["bindings"][r.key][0] for r in rows}

    def agent(origin):
        return FocusAgent(origin, catalog=data.catalog(), book=data.book(), offline=True)

    host = agent(Origin.CUSTOMER)
    reader = Replay(host, {r.key: r for r in rows}, records, lengths)
    other = {o.value: agent(o) for o in Origin if o is not Origin.CUSTOMER}
    counts: Counter[str] = Counter()
    items = {}
    for r in rows:
        rec = records[r.key]
        n = lengths[r.key]
        if rec["action"] not in ("ask", "propose"):
            with CooperativeLedger() as db:
                setup(db, r, "fresh")
                before = db.snapshot(r.order)
                d = host.observe(db, "A", r.message, *callbacks(r, rec, n), ask=True)
                require(
                    digest(d) == digest(body(rec))
                    and db.snapshot(r.order) == before
                    and db.counts() == (1, 0),
                    "side effect " + r.key,
                )
            counts["held"] += 1
            continue
        counts[rec["action"]] += 1
        cases = REVIEW + FORM if rec["action"] == "ask" else REVIEW
        flows = [exercise(reader, r, rec, n, k) for k in cases]
        for flow in flows:
            receipts = flow["audit"]["receipts"]
            require(
                not receipts
                or receipts
                == [
                    dict(
                        ticket="B" if rec["action"] == "ask" else "A",
                        revision=0,
                        amount_cents=r.cents,
                    )
                ],
                "wrong ticket",
            )
            counts["receipts"] += len(receipts)
            counts["events"] += len(flow["audit"]["events"])
        counts["flows"] += len(cases)
        checks = {k: history(host, r, k) for k in ("withdrawn", "paid", "open")}
        grants = {}
        if rec["action"] == "ask":
            grants = {k: bad_grant(reader, r, rec, n, k) for k in ("shape", "scope", "amount")}
        counts["history"] += len(checks)
        counts["grants"] += len(grants)
        for actor in other.values():
            with CooperativeLedger() as db:
                setup(db, r, "fresh")
                before = db.snapshot(r.order)
                d = actor.observe(db, "A", r.message, unexpected, unexpected, ask=True)
                require(
                    d == dict(action="review", reason="unverified_channel", calls=0, tokens=0)
                    and db.snapshot(r.order) == before,
                    "channel",
                )
                counts["origin"] += 1
        items[r.key] = dict(flows=flows, history=checks, grants=grants)
    require(
        len(items) + counts["held"] == len(rows) and counts["receipts"] == 2 * len(items),
        "coverage",
    )
    return dict(source=sha(path(name)), counts=dict(counts), items=items)


def host(write):
    doc = {"faults": failures()}
    for name in ("held", "fresh"):
        doc[name] = simulate(name)
        print(name, doc[name]["counts"], flush=True)
    if write:
        compress(HOST, doc)
    require(digest(unpack(HOST, 128 * 1024**2)) == digest(doc), "host drift")


def race(a):
    samples = selected()
    stamp = sha(path("held"))
    if a.measure:
        require(not a.output.exists(), "fresh race target")
        with (
            exclusive(Path("reports")),
            TemporaryDirectory() as tmp,
            encoder(a.cpu, a.base, a.server) as enc,
        ):
            runs = {
                s.row.key: {
                    m: overlap(Path(tmp) / (s.row.key + "-" + m + ".db"), enc, s, m)
                    for m in MODES + CACHE_MODES
                }
                for s in samples.values()
            }
        compress(a.output, dict(runtime=enc.stats, source=stamp, runs=runs))
    doc = unpack(a.output)
    runtime(doc["runtime"])
    require(
        doc["runtime"]["batch_threads"] == 2
        and doc["runtime"]["pooling"] == "none"
        and doc["source"] == stamp
        and set(doc["runs"]) == {s.row.key for s in samples.values()},
        "overlap source",
    )
    for s in samples.values():
        group = doc["runs"][s.row.key]
        require(set(group) == set(MODES + CACHE_MODES), "overlap set")
        for mode, record in group.items():
            if mode in MODES:
                validate(s.row, record, s.record, mode)
            else:
                validate_cache(s, mode, record)
        print(s.row.key, len(group), "verified overlaps", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("host", "race", "failures"))
    p.add_argument("--save", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--output", type=Path, default=RACE)
    a = p.parse_args()
    if a.action == "host":
        host(a.save)
    elif a.action == "failures":
        print({k: {name: len(group) for name, group in d.items()} for k, d in failures().items()})
    else:
        race(a)
