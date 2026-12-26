"""Recompute all decisions from vectors and independently run the preceding agent."""

from __future__ import annotations

import argparse
import base64
import math
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation import ARMS, CooperativeAgent, CooperativeLedger
from scripts.refund_cooperation_data import GROUPS, LOCK, REPORT, TRIAL, groups, verified
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_eval import read
from scripts.refund_history_check import setup
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require, totals
from scripts.refund_shift_fit import PACK
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save


def inputs(r, rec, n):
    def tokenize(text):
        require(text == r.text, "different text")
        return [0] * (n - 1) + [151643] if n <= 128 else []

    def infer(ids):
        require(len(ids) == rec["tokens"] == n <= 128 and rec["calls"] == 1, "cost")
        return PACK.unpack(base64.b64decode(rec["vector"], validate=True))

    return tokenize, infer


def replay(agent, r, rec, n):
    encode, embed = inputs(r, rec, n)
    calls = []

    def run(ids):
        calls.append(len(ids))
        return embed(ids)

    actual = one(agent, r, n, encode, run)
    require(type(rec["ms"]) in (float, int) and 0 < rec["ms"] < math.inf, "invalid latency")
    actual["ms"] = rec["ms"]
    if calls:
        actual["vector"] = rec["vector"]
    require(
        len(calls) == rec["calls"] <= 1 and digest(actual) == digest(rec),
        "changed decision " + r.key,
    )
    # An independent replay detects changes in the comparison arm or representation.
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        old = agent.history.observe(db, "A", r.message, encode, embed)
        require(db.counts() == (1, 0), "old side effect")
    if "arms" not in rec:
        require(actual == dict(old, ms=rec["ms"]) and rec["action"] == "discard", "discard")
        return
    require(
        old["calls"] == rec["history_calls"]
        and rec["arms"]["history"] == {k: old[k] for k in ("action", "reason")},
        "control " + r.key,
    )
    for decision in rec["arms"].values():
        if decision["action"] == "propose":
            require(rec["v3"]["action"] == old["action"] == "propose", "promotion")
        if decision["action"] == "ask":
            require(old["action"] in ("ask", "review"), "bypass")


def table(rows, records, arms=ARMS):
    out = {}
    for r in rows:
        x = records[r.key]
        fallback = {k: dict(action=x["action"], reason=x["reason"]) for k in arms}
        out[r.key] = dict(plan=dict(need=x["calls"]), arms=x.get("arms", fallback))
    results = {}
    for k in arms:
        stats = totals(rows, out, k)
        if k == "history":
            stats["calls"] = sum(records[r.key].get("history_calls", 0) for r in rows)
        stats["discard"] = sum(out[r.key]["arms"][k]["action"] == "discard" for r in rows)
        stats["missed_proposals"] = stats["positive"] - stats["correct"]
        require(
            stats["n"]
            == sum(
                stats[j]
                for j in ("correct", "wrong", "asked", "other_asks", "review", "stop", "discard")
            ),
            "coverage",
        )
        results[k] = stats
    return results


def profile(rows, records, arms=ARMS):
    return dict(
        arms=table(rows, records, arms),
        languages={
            lang: table([r for r in rows if r.lang == lang], records, arms)
            for lang in sorted({r.lang for r in rows})
        },
        errors={
            k: [
                r.key
                for r in rows
                if not r.gold
                and records[r.key].get("arms", {}).get(k, {}).get("action") in ("ask", "propose")
            ]
            for k in arms
        },
        missed=[
            r.key for r in rows if r.gold and records[r.key]["action"] not in ("ask", "propose")
        ],
        latency=latency([records[r.key]["ms"] for r in rows]),
    )


def summarize(doc, plan, parts):
    require(doc["plan"] == sha(LOCK) and doc["runs"] and not doc["interruptions"], "source")
    for run in doc["runs"].values():
        runtime(run)
    records = doc["records"]
    require(set(records) == set(plan["lengths"]), "incomplete")
    ag = CooperativeAgent()
    selected = ag.selected
    require(selected == plan["selected"], "changed readout")
    for rows in parts.values():
        for r in rows:
            replay(ag, r, records[r.key], plan["lengths"][r.key])
    stats = {k: profile(rows, records) for k, rows in parts.items()}
    authored = [r for k in GROUPS for r in parts[k]]
    mixed = [r for r in authored if int(r.group[2:]) > 24]
    warm = latency([records[r.key]["ms"] for r in authored])

    def get(k, arm=selected):
        return stats[k]["arms"][arm]

    zh = stats["request"]["languages"]["zh"]
    goals = plan["goals"]
    checks = dict(
        better_context=get("request")["asked"] > get("request", "history")["asked"],
        better_zh=zh[selected]["asked"] > zh["history"]["asked"],
        reduce_history=get("history")["other_asks"] < get("history", "history")["other_asks"],
        preserve_direct=get("direct")["correct"] >= get("direct", "history")["correct"] > 0,
        no_false=all(get(k)["wrong"] == goals["wrong"] for k in stats),
        withdraw=get("withdraw")["withdraw_asks"] == 0,
        other=all(
            get(k)["other_asks"] <= get(k, "history")["other_asks"]
            for k in ("other", "raw", "paired")
        ),
        limit=all(
            x["calls"] <= goals["calls"] and x["tokens"] <= goals["tokens"]
            for x in records.values()
        ),
        latency=warm["p95_ms"] < goals["p95_ms"],
    )
    return dict(
        schema="llmguard.cooperation.report.v1",
        plan=doc["plan"],
        trial=digest(doc),
        selected=selected,
        n=len(records),
        calls=sum(r["calls"] for r in records.values()),
        checks=checks,
        passes=all(checks.values()),
        groups=stats,
        latency=warm,
        code_switch=profile(mixed, records),
        explicit=table(authored, records),
        external={
            g: table([r for r in parts["paired"] if r.group == g], records)
            for g in sorted({r.group for r in parts["paired"]})
        },
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    result = summarize(unpack(trial), verified(), groups())
    if write:
        require(not report.exists(), "new report required")
        save(report, result)
    require(digest(result) == digest(read(report)), "incorrect report")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    result = verify(a.trial, a.report, write=a.save)
    print(result["checks"], result["latency"], result["calls"])
    print(result["explicit"])
