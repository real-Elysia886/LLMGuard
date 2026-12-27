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
from scripts.refund_grounding import Grounded, uncertain
from scripts.refund_grounding_data import COUNT, EXTRA, KINDS, catalog, groups
from scripts.refund_grounding_eval import (
    ARMS,
    DRAWS,
    LIVE,
    LOCK,
    REPORT,
    SEED,
    TRIAL,
    agents,
    order,
    verified,
)
from scripts.refund_grounding_fit import MODES
from scripts.refund_grounding_history import regression
from scripts.refund_grounding_rules import inspect_scope
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import slim
from scripts.refund_intent_data import digest
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import runtime, unpack

PROGRESS = ("ask", "propose")


def variants(r, previous, actual, absent, selected, item):
    """Independently reconstruct every choice on the same Q8 measurement."""
    prior = slim(previous)
    now = slim(actual)
    require(
        all(
            (d["calls"], d["tokens"]) == (prior["calls"], prior["tokens"]) for d in (actual, absent)
        ),
        "cost",
    )
    for d in (actual, absent):
        require(d["reason"] != "model_failure", "failed evaluation")
    initial = {k: prior[k] for k in ("action", "reason")}
    eligible = uncertain(prior)
    options = dict.fromkeys(ARMS, prior)
    if prior["action"] in PROGRESS or eligible:
        if eligible:
            require(
                before(r.text)
                and prior["calls"] == 1
                and previous["gate"] == "scored"
                and previous["arms"]["rules"]["action"] == "ask",
                "invalid recovery",
            )
        scope = inspect_scope(r.message, item)
        g = actual["grounding"]
        require(
            g["initial"] == initial and g["scope"] == scope and g["selected"] == selected,
            "wrong grounding",
        )
        require(absent["grounding"]["scope"] == inspect_scope(r.message, None), "catalog ablation")
        block = scope["hold"]
        if block:
            require(not g["heads"], "scored a blocked request")
            options = dict.fromkeys(ARMS, dict(prior, action="review", reason=block))
        elif scope["context"]:
            require(
                set(g["heads"]) == set(MODES)
                and prior["calls"] == 1
                and prior["action"] != "propose",
                "classifier scope",
            )
            if eligible:
                options["all"] = dict(prior, action="ask", reason="single_request")
            for mode, h in g["heads"].items():
                values = h["scores"]
                loser = max(x for k, x in values.items() if k != "request")
                gap = round(values["request"] - loser, 7)
                require(
                    gap == h["margin"]
                    and values[h["competing"]] == loser
                    and h["passed"] is (gap >= h["cut"]),
                    "margin",
                )
                if eligible:
                    options[mode] = (
                        options["all"] if h["passed"] else dict(prior, reason="uncertain_request")
                    )
                elif gap < 0.12:
                    options[mode] = dict(prior, action="review", reason="competing_intent")
        else:
            require(not eligible and not g["heads"], "changed compact input")
    else:
        require("grounding" not in actual and slim(absent) == prior, "unexpected recovery")
    options.update(tenth=prior, eleventh=options[selected], no_catalog=slim(absent))
    require(now == options["eleventh"], "wrong final arm " + r.key)
    for d in options.values():
        if d["action"] in PROGRESS and d != prior:
            require(eligible and d["action"] == "ask", "unbounded override")
    return options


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
            and results[r.key]["tenth"]["action"] in before_actions
            and results[r.key]["eleventh"]["action"] in after_actions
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
            r.key for r in rows if r.gold and results[r.key]["eleventh"]["action"] not in PROGRESS
        ],
        reasons={
            key: dict(
                Counter(results[r.key]["eleventh"]["reason"] for r in rows if r.gold == value)
            )
            for key, value in (("positive", True), ("negative", False))
        },
    )


def paired(rows, results):
    """Paired cluster bootstrap on topics. Samples are numbers of additional correct questions."""
    ids = sorted({r.group for r in rows})
    require(len(ids) == COUNT, "businesses")
    by_topic = {k: table([r for r in rows if r.group == k], results) for k in ids}
    rng = random.Random(SEED)
    values = [x["eleventh"]["asked"] - x["tenth"]["asked"] for x in by_topic.values()]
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


def gates(plan, main, languages, switched, external, reg, ms, cost):
    g = plan["goals"]
    a, b = (main["arms"][k] for k in LIVE)
    ext = external["arms"]["eleventh"]

    def better(d):
        return d["arms"]["eleventh"]["asked"] > d["arms"]["tenth"]["asked"]

    return dict(
        improved=better(main),
        zh=better(languages["zh"]),
        en=better(languages["en"]),
        switched=better(switched),
        proposals=b["correct"] == a["correct"] > 0,
        wrong=b["wrong"] == g["wrong"],
        unwanted=b["other_asks"] == g["unwanted"],
        support_wrong=ext["wrong"] == g["wrong"],
        support_unwanted=ext["other_asks"] == g["unwanted"],
        prior_errors=len(reg["tenth"]["fixed"]) == 40 and not reg["tenth"]["added"],
        no_added_regression_errors=not any(x["added"] for x in reg.values()),
        calls=b["calls"] == a["calls"] and ext["calls"] == external["arms"]["tenth"]["calls"],
        p95=ms["eleventh"]["p95_ms"] < g["p95_ms"],
        p95_with_inference=cost["eleventh"]["p95_ms"] < g["p95_ms"],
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
    selected = instances["eleventh"].selected
    require(selected == plan["selected"], "selected")
    items = catalog()
    missing = Grounded(Origin.CUSTOMER)
    others = [Grounded(o, catalog=items) for o in Origin if o != Origin.CUSTOMER]
    parts = groups()
    core = [r for k in KINDS for r in parts[k]]
    pressure = [r for k in EXTRA for r in parts[k]]
    cases = {}
    affected = {}
    for r in core + pressure:
        first, last = (data["live"][k][r.key] for k in LIVE)
        n = plan["lengths"][r.key]
        x = observe(instances["tenth"], r, n, first, first)
        y = observe(instances["eleventh"], r, n, first, last)
        z = observe(missing, r, n, first)
        cases[r.key] = variants(r, x, y, z, selected, items.find(r.order))
        if y["action"] != z["action"]:
            require(y["grounding"]["scope"]["catalog"] == "matched", "ungrounded change")
            affected[r.key] = dict(positive=r.gold, with_item=slim(y), without=slim(z))
        for other in others:
            require(
                slim(one(other, r, n, unexpected, unexpected))
                == dict(action="review", reason="unverified_channel", calls=0, tokens=0),
                "channel",
            )
    main = profile(core, cases)
    languages = {lang: profile([r for r in core if r.lang == lang], cases) for lang in ("zh", "en")}
    switched = profile(parts["switched"], cases)
    external = profile(pressure, cases)
    reg = regression()
    ms = {a: latency([x["ms"] for x in rec.values()]) for a, rec in data["live"].items()}
    cost = {
        a: latency([x["ms"] for x in rec.values() if x["calls"]]) for a, rec in data["live"].items()
    }
    checks = gates(plan, main, languages, switched, external, reg, ms, cost)
    return dict(
        schema="llmguard.grounding.report.v1",
        plan=sha(LOCK),
        trial=digest(data),
        selected=selected,
        checks=checks,
        passes=all(checks.values()),
        main=main,
        languages=languages,
        switched=switched,
        external=external,
        paired=paired(core, cases),
        catalog_changes=affected,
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
