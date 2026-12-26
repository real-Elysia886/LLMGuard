"""Rebuild nine studies and the two offline assistants without downloading models or starting servers."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from scripts import (
    refund_advisor_check,
    refund_alignment_check,
    refund_alignment_race,
    refund_assist_check,
    refund_cooperation_check,
    refund_dialogue_check,
    refund_dialogue_host,
    refund_dialogue_race,
    refund_handoff_check,
    refund_handoff_host,
    refund_history_check,
    refund_history_race,
    refund_resolver_check,
    refund_resolver_host,
    refund_shift_eval,
    refund_shift_host,
    refund_speaker_check,
    refund_speaker_host,
    refund_transfer_check,
    refund_transfer_host,
)
from scripts.qwen_base import sha
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, ROOT
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

INDEX = DATA / "refund-audit.json"
ROUNDS = (
    "shift",
    "transfer",
    "alignment",
    "history",
    "cooperation",
    "dialogue",
    "handoff",
    "speaker",
    "resolver",
)
SIZES = (2724, 3492, 6036, 336, 560, 3680, 624, 336, 768)


def inventory():
    # Exact bytes of the reference evidence, independent of the output location.
    files = [
        p
        for p in DATA.iterdir()
        if p.name != INDEX.name
        and p.name.startswith(("refund-", "bitext-", "clinc-", "massive-", "banking77-"))
    ]
    files.extend(ROOT / "docs" / f"refund-{k}-goal.md" for k in ROUNDS)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def counts(name):
    trial = DATA / f"refund-{name}-live.json.gz"
    lock = DATA / f"refund-{name}-lock.json"
    n = SIZES[ROUNDS.index(name)]
    data = unpack(trial)
    lens = read(lock)["lengths"]
    require(data["plan"] == sha(lock) and len(lens) == n, "plan " + name)
    arms = data["live"] if "live" in data else {name: data["records"]}
    expect = {"handoff": {"joint", "customer"}, "resolver": {"eighth", "ninth"}}.get(name, {name})
    require(set(arms) == expect, "missing live arm")
    calls = {}
    for arm, rows in arms.items():
        require(set(rows) == set(lens), "row keys")
        for k, r in rows.items():
            require(
                type(r["calls"]) is int
                and r["calls"] in (0, 1)
                and type(r["tokens"]) is int
                and r["tokens"] == lens[k] * r["calls"] <= 128,
                "inference budget " + k,
            )
        calls[arm] = sum(r["calls"] for r in rows.values())
    return dict(
        inputs=n, observations=n * len(arms), calls=calls, interruptions=len(data["interruptions"])
    )


def study(name):
    if name == "shift":
        d = refund_shift_eval
        report = d.summarize(d.load(d.TRIAL))
        require(digest(report) == digest(read(d.REPORT)), "shift report")
        host = refund_shift_host.verify()
    elif name == "transfer":
        live, report = refund_transfer_check.verify()
        host = refund_transfer_host.replay(live)
    elif name == "alignment":
        live, report = refund_alignment_check.verify()
        host = refund_alignment_check.host(live)
    elif name == "history":
        report = refund_history_check.verify()
        host = {k: report[k] for k in ("states", "questions", "flows")}
    elif name == "cooperation":
        report = refund_cooperation_check.verify()
        host = dict(replayed_in="dialogue.fifth")
    elif name == "dialogue":
        report = refund_dialogue_check.verify()
        host = refund_dialogue_host.verify()
    elif name == "handoff":
        report = refund_handoff_check.verify()
        host = refund_handoff_host.verify()
    elif name == "speaker":
        report = refund_speaker_check.verify()
        host = refund_speaker_host.verify()
    elif name == "resolver":
        report = refund_resolver_check.verify()
        host = refund_resolver_host.verify()
    else:
        raise ValueError("unrecognized study")
    gates = report.get("checks") or report["gates"]
    require(gates and all(type(x) is bool for x in gates.values()), "gate types")
    return dict(
        **counts(name), gates=gates, failed=[k for k, v in gates.items() if not v], host=host
    )


def races():
    trials = dict(
        first_three=len(refund_alignment_race.check()),
        history=len(refund_history_race.check()),
        **{
            k: sum(map(len, fn().values()))
            for k, fn in (
                ("fifth_sixth", refund_dialogue_race.check),
                ("handoff", refund_handoff_host.race),
                ("speaker", refund_speaker_host.race),
                ("resolver", refund_resolver_host.race),
            )
        },
    )
    require(list(trials.values()) == [13, 12, 40, 20, 20, 20], "missing concurrent observation")
    return trials


def check_index(path=INDEX):
    obj = read(path)
    require(
        obj["schema"] == "llmguard.refund.audit.v1"
        and obj["files"] == inventory()
        and list(obj["studies"]) == list(ROUNDS),
        "evidence inventory changed",
    )
    return obj


def audit(path=INDEX, *, write=False, log=print):
    before = inventory()
    studies = {}
    for i, name in enumerate(ROUNDS, 1):
        log(f"[{i}/9] {name}")
        studies[name] = d = study(name)
        log(f"  {d['observations']} observations verified, unmet targets {d['failed']}")
        gc.collect()
    log("Checking recorded races and reproducing both read-only assistants")
    overlaps = races()
    previews = dict(
        eighth=dict(guards=refund_advisor_check.verify(), cold=refund_advisor_check.verify_live()),
        ninth=dict(halves=refund_assist_check.verify(), batch=refund_assist_check.verify_live()),
    )
    require(before == inventory(), "files changed during audit")
    doc = dict(
        schema="llmguard.refund.audit.v1",
        studies=studies,
        overlaps=overlaps,
        previews=previews,
        files=before,
    )
    if write:
        save(path, doc)
    require(digest(check_index(path)) == digest(doc), "incorrect evidence summary")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=INDEX)
    p.add_argument(
        "--save", action="store_true", help="write a new reference file, refuses overwrite"
    )
    a = p.parse_args()
    obj = audit(a.index, write=a.save, log=lambda x: print(x, flush=True))
    print(
        "Replayed observations (including repeated controls)",
        sum(r["observations"] for r in obj["studies"].values()),
    )
    print("Recorded CPU overlaps", sum(obj["overlaps"].values()))
    print("Evidence matches. Unmet research targets above remain failures.")
