"""Recompute the complete comparison without importing the Q8 runtime."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation_check import inputs, table
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_check import replay
from scripts.refund_dialogue_data import GROUPS
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import HandoffAgent, Origin, precheck
from scripts.refund_handoff_data import (
    BASELINE,
    EARLIER,
    KINDS,
    LOCK,
    REPORT,
    STRESS,
    TRIAL,
    groups,
    regression,
    verified,
)
from scripts.refund_handoff_eval import LIVE
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

ARMS = ("joint", "structure", "customer")
# A manual sensitivity analysis, not a replacement for the original frozen trial.
REUSED = {
    "JD001": "pollination",
    "JD007": "incubator",
    "JD010": "rescue drill",
    "JD016": "star chart",
    "JD022": "snorkel kit",
}


def summary(rows, records):
    def counts(k):
        z = Counter((r.gold, records[r.key][k]["action"]) for r in rows)
        result = dict(
            n=len(rows),
            positive=sum(r.gold for r in rows),
            correct=z[True, "propose"],
            wrong=z[False, "propose"],
            asked=z[True, "ask"],
            other_asks=z[False, "ask"],
            calls=sum(records[r.key][k]["calls"] for r in rows),
        )
        for act in ("review", "stop", "discard"):
            result[act] = z[True, act] + z[False, act]
        result["missed_proposals"] = result["positive"] - result["correct"]
        require(
            sum(
                result[x]
                for x in ("correct", "wrong", "asked", "other_asks", "review", "stop", "discard")
            )
            == len(rows),
            "unaccounted",
        )
        return result

    return {k: counts(k) for k in ARMS}


def describe(rows, records):
    return dict(
        arms=summary(rows, records),
        languages={
            lang: summary([r for r in rows if r.lang == lang], records)
            for lang in sorted({r.lang for r in rows})
        },
        errors={
            a: [
                r.key
                for r in rows
                if not r.gold and records[r.key][a]["action"] in ("ask", "propose")
            ]
            for a in ARMS
        },
        missed=[
            r.key
            for r in rows
            if r.gold and records[r.key]["customer"]["action"] not in ("ask", "propose")
        ],
        reasons=dict(Counter(records[r.key]["customer"]["reason"] for r in rows)),
    )


def check_value(value):
    require(type(value["ms"]) in (float, int) and 0 < value["ms"] < math.inf, "invalid time")
    require(
        type(value["calls"]) is int
        and value["calls"] in (0, 1)
        and type(value["tokens"]) is int
        and (1 <= value["tokens"] <= 128 if value["calls"] else value["tokens"] == 0)
        and ("vector" in value) == bool(value["calls"])
        and value["reason"] != "model_failure",
        "cost",
    )


def slim(row):
    return {k: row[k] for k in ("action", "reason", "calls", "tokens")}


def compare(agent, r, baseline, n, measured=None):
    check_value(baseline)
    calls = []
    tokenize, embed = inputs(r, baseline, n)

    def use(ids):
        calls.append(len(ids))
        return embed(ids)

    final = one(agent, r, n, tokenize, use)
    require(len(calls) == final["calls"] and sum(calls) == final["tokens"], "cost " + r.key)
    if calls:
        final["vector"] = baseline["vector"]
    if measured is not None:
        check_value(measured)
        final["ms"] = measured["ms"]
        require(digest(final) == digest(measured), "changed result or embedding " + r.key)
    if final["action"] in ("ask", "propose"):
        require(
            final["action"] == baseline["action"] and final["reason"] == baseline["reason"],
            "promotion",
        )
    if not precheck(r.text):
        require(digest(dict(final, ms=baseline["ms"])) == digest(baseline), "unrelated drift")
    else:
        require(not calls and final["action"] not in ("ask", "propose"), "veto bypass")
    base = slim(baseline)
    current = slim(final)
    # Structural rejection comes first. Removing the speaker check leaves
    # exactly the sixth policy on all other inputs, at the original cost.
    structural = current if precheck(r.text, ownership=False) else base
    return dict(joint=base, structure=structural, customer=current)


def regression_check(agent):
    live = unpack(BASELINE)
    plan = read(EARLIER)
    require(live["plan"] == sha(EARLIER), "regression binding")
    parts = regression()
    records = live["records"]
    require(
        set(records) == {r.key for rows in parts.values() for r in rows}, "regression inventory"
    )
    values = {
        r.key: compare(agent, r, records[r.key], plan["lengths"][r.key])
        for rows in parts.values()
        for r in rows
    }
    keep = [r for k in GROUPS for r in parts[k] if r.group not in REUSED]
    all_rows = [r for rows in parts.values() for r in rows]
    external = parts["paired"] + parts["inserted"]
    return dict(
        n=len(values),
        trial=sha(BASELINE),
        all=summary(all_rows, values),
        composite=summary(external, values),
        groups={k: describe(rs, values) for k, rs in parts.items()},
        excluded=REUSED,
        sensitivity=table(keep, records, ("history", "fifth", "both")),
        archived_error=values["JDE017-2"],
        cases=values,
    )


def decisions(data, plan, parts):
    require(data["runs"] and data["plan"] == sha(LOCK) and set(data["live"]) == set(LIVE), "freeze")
    for stats in data["runs"].values():
        runtime(stats)
    lengths = plan["lengths"]
    for arm in LIVE:
        require(set(data["live"][arm]) == set(lengths), "incomplete trial")
    for item in data["interruptions"]:
        arm, key = item["key"].split("/")
        rec = item["interrupted"]
        require(
            item["plan"] == data["plan"]
            and item["errors"]
            and arm in LIVE
            and rec["calls"] == 1
            and rec["tokens"] == lengths[key]
            and rec["reason"] == "model_failure"
            and rec["action"] == "review",
            "interrupted evidence",
        )
    agents = {e: HandoffAgent(e) for e in Origin}
    active = agents.pop(Origin.CUSTOMER)
    result = {}
    for part in parts.values():
        for r in part:
            n = lengths[r.key]
            baseline = data["live"]["joint"][r.key]
            replay(active.policy, r, baseline, n)
            current = data["live"]["customer"][r.key]
            result[r.key] = compare(active, r, baseline, n, current)
            for origin, agent in agents.items():
                unknown = one(agent, r, n, unexpected, unexpected)
                require(
                    slim(unknown)
                    == dict(action="review", reason="unverified_channel", calls=0, tokens=0),
                    "incorrect channel " + origin.value + " " + r.key,
                )
                result[r.key][origin.value] = slim(unknown)
    return active, result


def checks(plan, fresh, old, timing):
    goal = plan["goals"]
    a = fresh["authored"]["arms"]

    def retain(stats):
        return stats["customer"]["correct"] == stats["joint"]["correct"] > 0 and (
            stats["customer"]["asked"] >= stats["joint"]["asked"] * goal["retention"] > 0
        )

    def total(group, k):
        return fresh["groups"][group]["arms"][k]

    return dict(
        retain=retain(a),
        regression_retain=retain(old["all"]),
        wrong=fresh["all"]["customer"]["wrong"] == old["all"]["customer"]["wrong"] == goal["wrong"],
        withdraw=total("withdraw", "customer")["other_asks"] == goal["withdraw_asks"],
        attributable=sum(total(k, "customer")["other_asks"] for k in ("relay", "retold"))
        == goal["relay_asks"],
        other=all(
            total(g, "customer")["other_asks"] <= total(g, "joint")["other_asks"]
            for g in ("history", "mixed", *STRESS)
        ),
        regression_asks=old["all"]["customer"]["other_asks"] == 0,
        savings=old["composite"]["customer"]["calls"]
        <= (1 - goal["save"]) * old["composite"]["joint"]["calls"],
        latency=timing["customer"]["p95_ms"] < goal["p95_ms"],
    )


def summarize(data):
    plan = verified()
    parts = groups()
    agent, values = decisions(data, plan, parts)
    old = regression_check(agent)
    authored = [r for k in KINDS for r in parts[k]]
    external = [r for k in STRESS for r in parts[k]]
    all_rows = authored + external
    timing = {arm: latency([data["live"][arm][r.key]["ms"] for r in authored]) for arm in LIVE}
    fresh = dict(
        all=summary(all_rows, values),
        authored=describe(authored, values),
        external=describe(external, values),
        groups={k: describe(rows, values) for k, rows in parts.items()},
        topics={
            g: summary([r for r in authored if r.group == g], values)
            for g in sorted({r.group for r in authored})
        },
        calls_ms={
            a: latency([x["ms"] for x in data["live"][a].values() if x["calls"]]) for a in LIVE
        },
        non_direct={
            e.value: dict(
                review=len(values),
                calls=0,
                missed_proposals=sum(
                    r.gold and values[r.key]["customer"]["action"] == "propose" for r in all_rows
                ),
                missed_questions=sum(
                    r.gold and values[r.key]["customer"]["action"] == "ask" for r in all_rows
                ),
            )
            for e in Origin
            if e != Origin.CUSTOMER
        },
        cases=values,
    )
    gates = checks(plan, fresh, old, timing)
    return dict(
        schema="llmguard.handoff.report.v1",
        plan=data["plan"],
        trial=digest(data),
        fresh=fresh,
        latency=timing,
        interruptions=len(data["interruptions"]),
        checks=gates,
        passes=all(gates.values()),
        old=old,
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    obj = summarize(unpack(trial))
    if write:
        save(report, obj)
    require(digest(obj) == digest(read(report)), "incorrect summary")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    result = verify(a.trial, a.report, write=a.save)
    print(result["checks"], result["latency"])
    for k in ("authored", "external"):
        print(k, result["fresh"][k]["arms"])
    print("regression", result["old"]["all"])
