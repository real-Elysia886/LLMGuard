"""Replay the actual chosen policy, including all erroneous questions. No live service."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.qwen_base import sha
from scripts.refund_dialogue_host import FORM, REVIEW, exercise
from scripts.refund_dialogue_race import MODES, overlap, validate
from scripts.refund_eval import read
from scripts.refund_handoff import HandoffAgent, Origin
from scripts.refund_handoff_data import DATA, HOST, LOCK, TRIAL, groups
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

RACE = DATA / "refund-handoff-race.json"
KEYS = ("RPZ001-0", "RPE002-0", "RPZ004-7", "RPE007-7")


def source():
    trial = unpack(TRIAL)
    require(trial["plan"] == sha(LOCK), "host plan")
    cases = {r.key: r for part in groups().values() for r in part}
    return HandoffAgent(Origin.CUSTOMER), cases, trial["live"]["customer"], read(LOCK)["lengths"]


def scenarios(inputs, trial):
    agent, cases, records, lengths = inputs
    require(set(cases) == set(records) == set(lengths), "incomplete host records")
    bad = []
    items = {}
    counts = Counter()
    counts.update(flows=0, events=0, receipts=0)
    for key, r in cases.items():
        rec = records[key]
        if rec["action"] not in ("ask", "propose"):
            continue
        counts[rec["action"]] += 1
        if not r.gold:
            bad.append(key)
        variants = REVIEW + FORM if rec["action"] == "ask" else REVIEW
        runs = [exercise(agent, r, rec, lengths[key], case) for case in variants]
        counts["flows"] += len(runs)
        counts["events"] += sum(len(x["audit"]["events"]) for x in runs)
        counts["receipts"] += sum(len(x["audit"]["receipts"]) for x in runs)
        items[key] = runs
    require(
        counts["ask"] and counts["propose"] and counts["receipts"] == 2 * len(items),
        "missing approval traces",
    )
    return dict(source=sha(trial), summary=dict(counts), errors=bad, items=items)


def verify(path=HOST, *, write=False):
    value = scenarios(source(), TRIAL)
    if write:
        compress(path, value)
    require(digest(unpack(path)) == digest(value), "changed host flows")
    return value["summary"]


def record(a, inputs, trial, keys):
    agent, cases, _, _ = inputs
    require(not a.path.exists(), "fresh path required")
    with TemporaryDirectory() as tmp, encoder_for(a.cpu, a.base, a.server) as (enc, _):
        results = {
            key: {
                mode: overlap(Path(tmp) / (key + mode + ".db"), agent, cases[key], enc, mode)
                for mode in MODES
            }
            for key in keys
        }
    save(a.path, dict(source=sha(trial), runtime=enc.stats, cases=results))


def verify_race(path, inputs, trial, keys):
    doc = read(path)
    _, cases, records, _ = inputs
    runtime(doc["runtime"])
    require(
        doc["source"] == sha(trial)
        and len(keys) == len(set(keys)) == 4
        and set(doc["cases"]) == set(keys),
        "race binding",
    )
    times = {}
    for key in keys:
        case = cases[key]
        rec = records[key]
        rows = doc["cases"][key]
        require(
            case.gold
            and case.lang == ("zh" if keys.index(key) % 2 == 0 else "en")
            and rec["action"] == ("ask" if key in keys[:2] else "propose")
            and rec["calls"] == 1
            and set(rows) == set(MODES),
            "race coverage",
        )
        times[key] = {m: validate(case, row, rec, m) for m, row in rows.items()}
    return times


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
