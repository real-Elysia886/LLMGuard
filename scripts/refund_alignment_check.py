"""Recompute every arm and disposition, check the declared targets and replay host actions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import ARMS, AlignmentAgent
from scripts.refund_alignment_data import ALL, cohorts
from scripts.refund_alignment_eval import NEW, PLAN, PRIOR_TRIAL, TRIAL, verify_plan
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer import Readouts
from scripts.refund_transfer_check import (
    breakdown,
    comparable,
    opportunities,
    replay,
    runtime,
    unpack,
)
from scripts.refund_transfer_data import save
from scripts.refund_transfer_host import build

REPORT = DATA / "refund-alignment-report.json"
HOST = DATA / "refund-alignment-host.json.gz"


def validate(data, plan, parts):
    require(data["plan"] == sha(PLAN) and data["runs"], "wrong trial")
    for stats in data["runs"].values():
        runtime(stats)
    records = data["records"]
    lengths = plan["lengths"]
    require(set(records) == set(lengths), "incomplete observations")
    for item in data["interruptions"]:
        k = item["key"]
        rec = item["interrupted"]
        require(
            item["plan"] == data["plan"]
            and item["errors"]
            and k in lengths
            and rec["action"] == "review"
            and rec["reason"] == "model_failure"
            and rec["calls"] == 1
            and rec["tokens"] == lengths[k]
            and rec["ms"] > 0,
            "interruption",
        )
    ag = AlignmentAgent()
    reader = Readouts(read(BINARY)["head"])
    old = unpack(PRIOR_TRIAL)["records"]
    require(
        set(old) == {r.key for k, part in parts.items() if k not in NEW for r in part},
        "regression coverage",
    )
    drift = []
    changes = []
    for part in parts.values():
        for r in part:
            key = r.key
            rec = records[key]
            replay(ag, reader, r, rec, lengths[key], ARMS)
            if rec["calls"]:
                require(
                    len(r.text) <= 360
                    and r.text.count("[sum]") == 1
                    and r.text.count("[id]") == 1
                    and not any(ch.isdigit() for ch in r.text),
                    "mask",
                )
            if key not in old:
                continue
            a = comparable(old[key])
            b = comparable(rec, ARMS)
            if (
                b["arms"]["transfer"] != a["arms"]["guarded"]
                or b["arms"]["previous"] != a["arms"]["previous"]
                or b["arms"]["v3"] != a["arms"]["v3"]
                or a["calls"] != int(b["plan"].get("eligible", False))
            ):
                drift.append(key)
            if a["calls"] and a["vector"] != b.get("vector"):
                changes.append(key)
    return dict(n=len(old), changed=drift, vector_drift=changes)


def profile(rows, out):
    table = breakdown(rows, out, ARMS)
    if set(r.group for r in rows) <= set(ALL):
        table["intents"] = {
            label: breakdown([r for r in rows if r.group == label], out, ARMS)["arms"]
            for label in sorted({r.group for r in rows})
        }
    table["workload"] = {
        arm: dict(
            missed=v["positive"] - v["correct"],
            unserved=v["positive"] - opportunities(v),
            human=v["review"],
            second_turn=v["asked"] + v["other_asks"],
        )
        for arm, v in table["arms"].items()
    }
    table["paths"] = dict(Counter(out[r.key]["plan"]["path"] for r in rows))
    table["discard"] = [r.key for r in rows if out[r.key]["action"] == "discard"]
    table["extra_calls"] = [
        r.key for r in rows if out[r.key]["calls"] and not out[r.key]["plan"]["eligible"]
    ]
    return table


def targets(parts, stats, plan, stability, records):
    req = plan["goals"]
    main = stats[req["primary"]]["arms"]
    paired = stats["bilingual"]["arms"]
    current = {k: x["arms"]["guarded"] for k, x in stats.items()}
    gates = {
        "main_over_" + arm: opportunities(main["guarded"]) > opportunities(main[arm])
        for arm in req["beat"]
    }
    gates.update(
        bilingual_gain=opportunities(paired["guarded"]) > opportunities(paired[req["bilingual"]]),
        bilingual_retained=paired["guarded"]["correct"] >= req["correct_min"],
        zero_false=all(not v["wrong"] for v in current.values()),
        zero_withdraw_asks=all(not v["withdraw_asks"] for v in current.values()),
        zero_regression_asks=all(not current[k]["other_asks"] for k in parts if k not in NEW),
        zero_unrelated_asks=all(
            not current[k]["other_asks"] for k in ("main", "paraphrase", "external")
        ),
        latency=stats["bilingual"]["latency"]["p95_ms"] < req["p95_ms"],
        same_baselines=not stability["changed"],
        budget=all(
            0 <= r["calls"] <= req["max_calls"] and 0 <= r["tokens"] <= req["tokens"]
            for r in records.values()
        ),
    )
    return gates


def summarize(data):
    plan = verify_plan()
    parts = cohorts()
    stability = validate(data, plan, parts)
    records = {k: comparable(r, ARMS) for k, r in data["records"].items()}
    metrics = {name: profile(rows, records) for name, rows in parts.items()}
    checks = targets(parts, metrics, plan, stability, records)
    return dict(
        schema="llmguard.alignment.report.v1",
        trial=digest(data),
        plan=data["plan"],
        groups=metrics,
        total=len(records),
        new=sum(len(parts[k]) for k in NEW),
        runs=data["runs"],
        failures=len(data["interruptions"]),
        calls=sum(x["calls"] for x in records.values()),
        stability=stability,
        checks=checks,
        passes=all(checks.values()),
    )


def verify(trial=TRIAL, report=REPORT):
    data = unpack(trial)
    actual = summarize(data)
    require(digest(actual) == digest(read(report)), "alignment report")
    return data, actual


def host(data, trial=TRIAL, path=HOST, *, write=False):
    archive = build(AlignmentAgent(), cohorts(), data, read(PLAN)["lengths"], trial)
    if write:
        compress(path, archive)
    require(digest(archive) == digest(unpack(path)), "second turn audit")
    return archive["summary"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--host", type=Path, default=HOST)
    args = p.parse_args()
    if args.save:
        data = unpack(args.trial)
        report = summarize(data)
        save(args.report, report)
    else:
        data, report = verify(args.trial, args.report)
    print(report["checks"], report["stability"], flush=True)
    for key, group in report["groups"].items():
        print(key, group["arms"]["guarded"], group["latency"]["p95_ms"], flush=True)
    print(host(data, args.trial, args.host, write=args.save))


if __name__ == "__main__":
    main()
