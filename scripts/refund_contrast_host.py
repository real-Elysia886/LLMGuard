"""Check every twelfth-round workflow and two-connection CPU overlaps, including new questions."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_casework import safeguards, simulate
from scripts.refund_contrast_data import groups
from scripts.refund_contrast_eval import HOST, LIVE, LOCK, RACE, TRIAL, agents
from scripts.refund_eval import read
from scripts.refund_handoff_host import record, verify_race
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import unpack

# First new clarification and first correct proposal in each language in collection order.
KEYS = ("CTZ007-0", "CTE001-0", "CTZ005-4", "CTE002-4")


def source(arm="twelfth"):
    data = unpack(TRIAL)
    require(data["plan"] == sha(LOCK) and arm in LIVE, "host binding")
    return (
        agents()[arm],
        {r.key: r for rows in groups().values() for r in rows},
        data["live"][arm],
        read(LOCK)["lengths"],
    )


def race(path=RACE):
    info = source()
    require(all(info[2][k]["reason"] == "isolated_request" for k in KEYS[:2]), "wrong branch")
    baseline = source("eleventh")[2]
    require(all(baseline[k]["action"] == "review" for k in KEYS[:2]), "not a new question")
    return verify_race(path, info, TRIAL, KEYS)


def verify(path=HOST, *, write=False):
    result = {k: simulate(source(k), TRIAL) for k in LIVE}
    result["safeguards"] = safeguards(source())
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
        record(a, source(), TRIAL, KEYS)
    print(race(a.path), flush=True)
    print(verify(a.host, write=a.save))
