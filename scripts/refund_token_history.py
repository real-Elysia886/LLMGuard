"""Regression only. Observe all fourteen-round cases once through the new reader before a fresh trial."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_components_eval import REPORT, TRIAL
from scripts.refund_components_host import inputs
from scripts.refund_components_services import book, catalog
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_collect import headroom, prefix
from scripts.refund_token_agent import Tokens
from scripts.refund_token_collect import FOLDER
from scripts.refund_token_fit import MODEL
from scripts.refund_token_model import Model
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_replay import (
    LOCAL,
    NEW,
    OLD,
    compare,
    consequences,
    conservation,
    measured,
    metadata,
    table,
)
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_eval import resume

HISTORY = FOLDER / "history.json.gz"
SUMMARY = FOLDER / "diagnosis.json.gz"
GUARDS = ("agent", "scope", "model", "runtime", "collect", "fit", "history", "replay")


def stamp():
    return digest(
        [
            sha(TRIAL),
            sha(REPORT),
            sha(MODEL),
            *[study_sha(ROOT / f"scripts/refund_token_{k}.py") for k in GUARDS],
        ]
    )


def instance(offline=True, absent=False):
    return Tokens(
        Origin.CUSTOMER,
        catalog=catalog(),
        book=book("absent" if absent else "ready"),
        model=Model(read(MODEL)),
        offline=offline,
    )


def collect(a):
    require(not a.output.exists(), "choose fresh output")
    rows, _, lengths = inputs()
    seq = list(rows)
    plan = stamp()
    path = a.journal
    count, run = prefix(path, plan, seq)
    if count < len(rows):
        headroom(2130, a.wait)
        with encoder(a.cpu, a.base, a.server) as enc, path.open("a", encoding="utf8") as f:
            agent = instance(False)
            for i, key in enumerate(seq[count:], count + 1):
                entry = dict(key=key, plan=plan, run=str(run + 1), runtime=enc.stats)
                headroom(1120, a.wait)
                measured(enc, agent, rows[key], lengths[key], f, entry)
                if i % 300 == 0:
                    print("history", i, len(rows), flush=True)
        del enc
    records, failures, runs = resume(path, plan)
    require(list(records) == seq and plan == stamp(), "incomplete history")
    compress(
        a.output,
        dict(sequence=digest(seq), plan=plan, runs=runs, interruptions=failures, records=records),
    )


def summarize(path):
    rows, live, lengths = inputs()
    prior = unpack(REPORT)["cases"]
    old = live[OLD]
    agent = instance()
    absent = instance(absent=True)
    data = unpack(path, 128 * 1024**2)
    metadata(data, stamp(), list(rows))
    require(list(data["records"]) == list(rows), "missing rows")
    cases = {}
    checks = {}
    for key, r in rows.items():
        rec = data["records"][key]
        match, details = compare(agent, r, old[key], rec, lengths[key], absent=absent)
        require(match[LOCAL]["action"] == prior[key]["local"]["action"], "prior local mismatch")
        cases[key] = match
        checks[key] = details
    languages = {
        lang: table([r for r in rows.values() if r.lang == lang], cases) for lang in ("zh", "en")
    }
    affected = [k for k, v in checks.items() if v["extra"]]
    return dict(
        source=sha(path),
        plan=stamp(),
        all=table(rows.values(), cases),
        languages=languages,
        sets=conservation(rows.values(), cases),
        errors=consequences(rows.values(), cases),
        changed=[k for k, v in checks.items() if v["drift"]],
        maximum=max(v["delta"] for v in checks.values() if v["delta"] is not None),
        shared=sum(v["delta"] is not None for v in checks.values()),
        extra=affected,
        from_extra=sum(cases[k][NEW]["action"] == "ask" for k in affected),
        cases=cases,
        checks=checks,
    )


def verify(path=HISTORY, report=SUMMARY, *, write=False):
    result = summarize(path)
    if write:
        compress(report, result)
    require(digest(unpack(report)) == digest(result), "changed regression")
    print(
        "history",
        result["maximum"],
        "old calls",
        result["shared"],
        "drift",
        result["changed"],
        "extra",
        len(result["extra"]),
        "asked",
        result["from_extra"],
        result["sets"],
    )
    for k, d in result["all"].items():
        print(
            k,
            d["asked"],
            [z[k]["asked"] for z in result["languages"].values()],
            d["other_asks"],
            result["errors"][k][:6],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--output", type=Path, default=HISTORY)
    p.add_argument("--report", type=Path, default=SUMMARY)
    p.add_argument("--journal", type=Path, default=Path("reports/token-history.jsonl"))
    p.add_argument("--wait", type=int, default=240)
    p.add_argument("--measure", action="store_true")
    a = p.parse_args()
    if a.measure:
        with exclusive(a.journal.parent):
            collect(a)
    verify(a.output, a.report, write=a.measure)
