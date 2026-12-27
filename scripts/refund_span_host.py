"""All simulated host branches and real two-connection overlaps for the thirteenth study."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_casework import safeguards, simulate
from scripts.refund_eval import read
from scripts.refund_handoff_host import record, verify_race
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_data import groups
from scripts.refund_span_eval import HOST, LIVE, LOCK, RACE, TRIAL, agents
from scripts.refund_transfer_check import unpack


def inputs():
    trial = unpack(TRIAL)
    lengths = read(LOCK)["lengths"]
    rows = {r.key: r for part in groups().values() for r in part}
    require(
        trial["plan"] == sha(LOCK)
        and all(set(trial["live"][a]) == set(rows) == set(lengths) for a in LIVE),
        "unbound host records",
    )
    return rows, trial["live"], lengths


def selection():
    """First actual new clarification and first valid proposal for each language."""
    rows, live, lengths = inputs()
    old, new = [live[k] for k in LIVE]
    keys = tuple(
        next(
            r.key
            for r in rows.values()
            if r.gold
            and r.lang == lang
            and new[r.key]["action"] == action
            and new[r.key]["calls"] == 1
            and (
                action == "propose"
                or (old[r.key]["action"] == "review" and new[r.key]["reason"] == "supported_span")
            )
        )
        for action in ("ask", "propose")
        for lang in ("zh", "en")
    )
    return (
        agents()[LIVE[1]],
        {k: rows[k] for k in keys},
        {k: new[k] for k in keys},
        {k: lengths[k] for k in keys},
    ), keys


def race(path=RACE):
    records, keys = selection()
    return verify_race(path, records, TRIAL, keys)


def verify(path=HOST, *, write=False):
    rows, live, lengths = inputs()
    models = agents()
    config = {k: (models[k], rows, live[k], lengths) for k in LIVE}
    result = {k: simulate(config[k], TRIAL) for k in LIVE}
    result["safeguards"] = safeguards(config[LIVE[1]])
    if write:
        require(not path.exists(), "new host output required")
        compress(path, result)
    require(digest(result) == digest(unpack(path)), "changed workflow")
    return dict(
        safeguards=result["safeguards"]["counts"], **{k: result[k]["summary"] for k in LIVE}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=RACE)
    p.add_argument("--host", type=Path, default=HOST)
    a = p.parse_args()
    if a.measure:
        records, keys = selection()
        record(a, records, TRIAL, keys)
    print(race(a.path), flush=True)
    print(verify(a.host, write=a.save))
