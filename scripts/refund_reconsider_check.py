"""Recompute every action, counterfactual and predeclared outcome from the frozen observations."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import slim
from scripts.refund_intent_data import digest
from scripts.refund_reconsider import Reconsider, additional_hold
from scripts.refund_reconsider_data import EXTRA, KINDS, groups
from scripts.refund_reconsider_eval import (
    ARMS,
    DRAWS,
    LIVE,
    LOCK,
    OLD,
    PRIOR,
    REPORT,
    SEED,
    TRIAL,
    agents,
    order,
    verified,
)
from scripts.refund_reconsider_fit import MODES
from scripts.refund_resolver_check import observe
from scripts.refund_resolver_eval import groups as prior
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import runtime, unpack

PROGRESS = ("ask", "propose")


def check_score(row):
    require(row["passed"] is (row["score"] >= row["cut"]), "invalid decision")


def variants(r, previous, actual, selected):
    """Change just one decision on the same encoded input. No re-scoring held requests."""
    before_d = slim(previous)
    now = slim(actual)
    hold = additional_hold(r.message)
    if hold:
        require(
            now
            == dict(
                action="stop" if hold == "possible_stop" else "review",
                reason=hold,
                calls=0,
                tokens=0,
            ),
            "host filter",
        )
    else:
        require(
            previous["calls"] == actual["calls"] and previous["tokens"] == actual["tokens"],
            "changed cost",
        )
    screened = now if hold else before_d
    decisions = dict.fromkeys(ARMS, screened)
    decisions["ninth"] = before_d
    eligible = (
        not hold and previous["action"] == "review" and previous["reason"] == "uncertain_context"
    )
    require(eligible == ("second" in actual), "scope")
    if eligible:
        opinion = actual["second"]
        require(
            before(r.text)
            and previous["calls"] == 1
            and previous["gate"] == "scored"
            and previous["arms"]["rules"]["action"] == "ask"
            and opinion["selected"] == selected
            and set(opinion["intent"]) == set(MODES)
            and opinion["initial"] == before_d["reason"],
            "provenance",
        )
        check_score(opinion["role"])
        for score in opinion["intent"].values():
            check_score(score)
        role = opinion["role"]["passed"]
        intent = opinion["intent"][selected]["passed"]

        def choose(own, current):
            if own and current:
                return dict(screened, action="ask", reason="confirmed_context")
            return dict(
                screened, reason="second_intent_uncertain" if own else "second_role_uncertain"
            )

        decisions.update(
            all=choose(True, True), role=choose(role, True), intent=choose(True, intent)
        )
        for m in MODES:
            decisions[m] = choose(role, opinion["intent"][m]["passed"])
    decisions["tenth"] = decisions[selected]
    require(now == decisions["tenth"], "not the selected policy")
    for item in decisions.values():
        if item["action"] in PROGRESS and item != before_d:
            require(item["action"] == "ask" and eligible, "new proposal or unsafe override")
    return decisions


def table(rows, results):
    values = {}
    for arm in ARMS:
        pairs = [(r, results[r.key][arm]) for r in rows]
        counts = Counter((r.gold, d["action"]) for r, d in pairs)
        pos = sum(r.gold for r in rows)
        correct = counts[True, "propose"]
        asked = counts[True, "ask"]
        require(
            sum(n for (_, k), n in counts.items() if k in (*PROGRESS, "review", "stop", "discard"))
            == len(rows),
            "actions",
        )
        values[arm] = dict(
            n=len(rows),
            positive=pos,
            negative=len(rows) - pos,
            correct=correct,
            asked=asked,
            wrong=counts[False, "propose"],
            other_asks=counts[False, "ask"],
            review=counts[False, "review"] + counts[True, "review"],
            stop=counts[False, "stop"] + counts[True, "stop"],
            discard=counts[False, "discard"] + counts[True, "discard"],
            missed_proposals=pos - correct,
            missed=pos - correct - asked,
            calls=sum(d["calls"] for r, d in pairs),
            tokens=sum(d["tokens"] for r, d in pairs),
        )
    return values


def transitions(rows, results):
    def keys(before_actions, after_actions, gold):
        return [
            r.key
            for r in rows
            if r.gold is gold
            and results[r.key]["ninth"]["action"] in before_actions
            and results[r.key]["tenth"]["action"] in after_actions
        ]

    hold = ("stop", "discard", "review")
    return dict(
        new_asks=keys(hold, ("ask",), True),
        lost_asks=keys(("ask",), hold, True),
        new_errors=keys(hold, PROGRESS, False),
        fixed=keys(PROGRESS, hold, False),
        lost_proposals=keys(("propose",), hold, True),
        stop_to_review=keys(("stop",), ("review",), False),
    )


def profile(rows, results):
    return dict(
        arms=table(rows, results),
        changes=transitions(rows, results),
        failures={
            k: [r.key for r in rows if not r.gold and results[r.key][k]["action"] in PROGRESS]
            for k in ARMS
        },
        missed=[
            r.key for r in rows if r.gold and results[r.key]["tenth"]["action"] not in PROGRESS
        ],
        reasons={
            key: dict(Counter(results[r.key]["tenth"]["reason"] for r in rows if r.gold == value))
            for key, value in (("positive", True), ("negative", False))
        },
    )


def paired(rows, results):
    """Paired cluster bootstrap on topics. Samples are numbers of additional correct questions."""
    ids = sorted({r.group for r in rows})
    require(len(ids) == 40, "businesses")
    by_topic = {k: table([r for r in rows if r.group == k], results) for k in ids}
    rng = random.Random(SEED)
    values = [x["tenth"]["asked"] - x["ninth"]["asked"] for x in by_topic.values()]
    samples = sorted(sum(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    return dict(
        seed=SEED,
        draws=DRAWS,
        wins=sum(v > 0 for v in values),
        losses=sum(v < 0 for v in values),
        ties=values.count(0),
        delta=sum(values),
        interval=[samples[249], samples[9749]],
        topics=by_topic,
    )


def regression(instances, selected):
    data = unpack(OLD)
    lengths = read(PRIOR)["lengths"]
    rows = [r for part in prior().values() for r in part]
    old = data["live"]["ninth"]
    require(
        len(rows) == 768
        and data["plan"] == sha(PRIOR)
        and {r.key for r in rows} == set(old) == set(lengths),
        "regression inventory",
    )
    cases = {}
    for r in rows:
        n, first = lengths[r.key], old[r.key]
        x = observe(instances["ninth"], r, n, first, first)
        y = observe(instances["tenth"], r, n, first)
        cases[r.key] = variants(r, x, y, selected)
    return dict(trial=sha(OLD), cases=cases, overall=profile(rows, cases))


def gates(plan, main, languages, casual, external, reg, ms, cost):
    g = plan["goals"]
    a, b = (main["arms"][k] for k in LIVE)
    ext = external["arms"]["tenth"]

    def better(x):
        return x["arms"]["tenth"]["asked"] > x["arms"]["ninth"]["asked"]

    return dict(
        improved=better(main),
        zh=better(languages["zh"]),
        en=better(languages["en"]),
        casual_switched=better(casual),
        proposals=b["correct"] == a["correct"] > 0,
        wrong=b["wrong"] == g["wrong"],
        unwanted=b["other_asks"] == g["unwanted"],
        support_wrong=ext["wrong"] == g["wrong"],
        support_unwanted=ext["other_asks"] == g["unwanted"],
        regression=not reg["overall"]["changes"]["new_errors"],
        calls=b["calls"] <= a["calls"],
        p95=ms["tenth"]["p95_ms"] < g["p95_ms"],
        p95_with_inference=cost["tenth"]["p95_ms"] < g["p95_ms"],
    )


def check_live(data, plan):
    sequence = [arm + "/" + r.key for _, arm, r in order()]
    keys = set(plan["lengths"])
    require(
        data["plan"] == sha(LOCK)
        and data["sequence"] == digest(sequence)
        and data["runs"]
        and set(data["live"]) == set(LIVE)
        and all(set(x) == keys for x in data["live"].values()),
        "coverage or plan",
    )
    for stats in data["runs"].values():
        runtime(stats)
    for item in data["interruptions"]:
        arm, key = item["key"].split("/")
        x = item["interrupted"]
        require(
            item["plan"] == data["plan"]
            and arm in LIVE
            and item["errors"]
            and x["action"] == "review"
            and x["reason"] == "model_failure"
            and x["calls"] == 1
            and x["tokens"] == plan["lengths"][key],
            "bad interruption",
        )


def summarize(data):
    plan = verified()
    check_live(data, plan)
    instances = agents()
    selected = instances["tenth"].selected
    require(selected == plan["selected"], "selected")
    others = [Reconsider(o) for o in Origin if o != Origin.CUSTOMER]
    parts = groups()
    core = [r for k in KINDS for r in parts[k]]
    pressure = [r for k in EXTRA for r in parts[k]]
    cases = {}
    for r in core + pressure:
        first, last = (data["live"][k][r.key] for k in LIVE)
        n = plan["lengths"][r.key]
        x = observe(instances["ninth"], r, n, first, first)
        # Bind every shared vector to the independently measured baseline.
        y = observe(instances["tenth"], r, n, first, last)
        cases[r.key] = variants(r, x, y, selected)
        for other in others:
            require(
                slim(one(other, r, n, unexpected, unexpected))
                == dict(action="review", reason="unverified_channel", calls=0, tokens=0),
                "channel",
            )
    main = profile(core, cases)
    languages = {lang: profile([r for r in core if r.lang == lang], cases) for lang in ("zh", "en")}
    casual = profile(parts["casual"] + parts["switched"], cases)
    external = profile(pressure, cases)
    reg = regression(instances, selected)
    ms = {a: latency([x["ms"] for x in rec.values()]) for a, rec in data["live"].items()}
    cost = {
        a: latency([x["ms"] for x in rec.values() if x["calls"]]) for a, rec in data["live"].items()
    }
    checks = gates(plan, main, languages, casual, external, reg, ms, cost)
    return dict(
        schema="llmguard.reconsider.report.v1",
        plan=sha(LOCK),
        trial=digest(data),
        selected=selected,
        checks=checks,
        passes=all(checks.values()),
        main=main,
        languages=languages,
        casual_switched=casual,
        external=external,
        paired=paired(core, cases),
        groups={k: profile(rows, cases) for k, rows in parts.items()},
        sources={
            g: profile([r for r in pressure if r.group == g], cases)
            for g in sorted({r.group for r in pressure})
        },
        latency=ms,
        calls_ms=cost,
        interruptions=len(data["interruptions"]),
        non_direct=len(cases) * len(others),
        cases=cases,
        regression=reg,
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    result = summarize(unpack(trial))
    if write:
        require(not report.exists(), "choose new report")
        compress(report, result)
    require(digest(result) == digest(unpack(report)), "report mismatch")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    doc = verify(a.trial, a.report, write=a.save)
    print(doc["checks"], doc["latency"], doc["calls_ms"])
    print({k: v for k, v in doc["paired"].items() if k != "topics"})
    for k in ("main", "external"):
        for arm, v in doc[k]["arms"].items():
            print(k, arm, v, doc[k]["failures"][arm][:6])
