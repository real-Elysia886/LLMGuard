"""Rebuild both live arms, each paired comparison and all frozen counterfactuals."""

from __future__ import annotations

import argparse
import base64
import random
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_contrast_agent import Scoped
from scripts.refund_contrast_data import COUNT, KINDS, PAIRS, catalog, groups
from scripts.refund_contrast_eval import (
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
from scripts.refund_contrast_external import EXTRA
from scripts.refund_contrast_features import signals
from scripts.refund_contrast_fit import MODES, channel_for, supported
from scripts.refund_contrast_gate import support
from scripts.refund_contrast_history import regression
from scripts.refund_contrast_scope import evidence
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_host import unexpected
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import slim
from scripts.refund_intent_data import digest
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK
from scripts.refund_transfer_check import runtime, unpack

PROGRESS = ("ask", "propose")


def variants(r, previous, actual, absent, agent, item):
    """Recompute the competing decisions using only the first live vector and verified labels."""
    old = slim(previous)
    require(
        all(
            (d["calls"], d["tokens"]) == (old["calls"], old["tokens"])
            and d["reason"] != "model_failure"
            for d in (actual, previous, absent)
        ),
        "model cost",
    )
    initial = {k: old[k] for k in ("reason", "action")}
    other = dict.fromkeys(ARMS, old)
    g = previous.get("grounding")
    h = actual.get("contrast")
    require(
        g == actual.get("grounding")
        and {k: v for k, v in previous.items() if k not in ("action", "reason", "ms")}
        == {k: v for k, v in actual.items() if k not in ("action", "reason", "ms", "contrast")},
        "earlier layers",
    )
    if not g or not g["heads"]:
        require(not h and slim(actual) == old, "outside context")
    else:
        lead = before(r.text)
        role = g["heads"]
        require(
            lead
            and not g["scope"]["hold"]
            and g["scope"]["context"]
            and old["calls"] == 1
            and old["action"] in ("ask", "review")
            and previous["gate"] == "scored"
            and previous["arms"]["rules"]["action"] == "ask",
            "unbound positive",
        )
        scope = evidence(lead, item, agent.table)
        blank = evidence(lead, item, {})
        ch = scope["channel"]
        agree = support(role, ch)
        require(
            h
            and h["initial"] == initial
            and h["selected"] == agent.selected
            and h["channel"] == ch
            and h["hold"] == scope["hold"]
            and h["support"] is agree,
            "changed scope",
        )
        v = PACK.unpack(base64.b64decode(previous["vector"], validate=True))
        x = signals(lead, item)
        orig = channel_for(lead, item)
        scores = {k: model.score(x, v, orig) for k, model in agent.heads.items()}

        def decision(*, hold=None, ok=True, pass_score=True):
            if hold or not ok or not pass_score:
                return dict(
                    old,
                    action="review",
                    reason=hold or ("evidence_conflict" if not ok else "possible_interference"),
                )
            return (
                old
                if old["action"] == "ask"
                else dict(old, action="ask", reason="isolated_request")
            )

        other["all"] = decision()
        other["scope_only"] = decision(hold=scope["hold"])
        other["agreement_only"] = decision(ok=agree)
        other["balanced"] = decision(
            ok=supported(role, orig), pass_score=scores["lexical"]["passed"]
        )
        chosen = agent.selected
        for mode in MODES:
            if scope["hold"]:
                require(not h["scores"], "scored despite local hold")
                other[mode] = other["scope_only"]
            else:
                cut = agent.board["full"][mode]["cut"][ch]
                yes = scores[mode]["score"] >= cut
                require(h["scores"][mode] == dict(scores[mode], cut=cut, passed=yes), "wrong score")
                other[mode] = decision(ok=agree, pass_score=yes)
        for label, s, variant in (
            ("unstratified", scope, "pooled"),
            ("without_table", blank, "without_table"),
        ):
            key = "pooled" if variant == "pooled" else s["channel"]
            cut = agent.board[variant][chosen]["cut"]
            other[label] = decision(
                hold=s["hold"],
                ok=support(role, s["channel"]),
                pass_score=not s["hold"] and scores[chosen]["score"] >= cut[key],
            )
        other["twelfth"] = other[chosen]
    other["no_catalog"] = slim(absent)
    require(other["twelfth"] == slim(actual) and set(other) == set(ARMS), "final decision " + r.key)
    for k, d in other.items():
        if k != "no_catalog":
            require((old["action"] == "propose") == (d["action"] == "propose"), "changed proposal")
        if d["action"] == "ask" and old["action"] != "ask" and k != "no_catalog":
            require(
                h
                and previous["gate"] == "scored"
                and old["action"] == "review"
                and old["calls"] == 1,
                "new route",
            )
    return other


def matched(parts, results):
    """Within each order/language, compare the exact original request with all five insertions."""
    pairs = {}
    for kind in PAIRS:
        for clean, extra in zip(parts["casual"], parts[kind], strict=True):
            require(
                (clean.order, clean.lang, clean.cents, clean.group)
                == (extra.order, extra.lang, extra.cents, extra.group)
                and clean.gold
                and not extra.gold,
                "bad matching",
            )
            pairs.setdefault(clean.key, {})[kind] = extra.key

    def row(arm, keys):
        def moved(k):
            return results[k][arm]["action"] in PROGRESS

        def good(k, positions):
            return moved(k) and not any(moved(pairs[k][name]) for name in positions)

        return dict(
            n=len(keys),
            kept=sum(moved(k) for k in keys),
            isolated=sum(good(k, PAIRS[:3]) for k in keys),
            complete=sum(good(k, PAIRS) for k in keys),
            leaked={name: sum(moved(pairs[k][name]) for k in keys) for name in PAIRS},
        )

    def block(keys):
        return {a: row(a, keys) for a in ARMS}

    return dict(
        controls=pairs,
        all=block(list(pairs)),
        languages={
            lang: block([r.key for r in parts["casual"] if r.lang == lang]) for lang in ("zh", "en")
        },
        topics={
            g: block([r.key for r in parts["casual"] if r.group == g])
            for g in sorted({r.group for r in parts["casual"]})
        },
    )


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
            and results[r.key]["eleventh"]["action"] in before_actions
            and results[r.key]["twelfth"]["action"] in after_actions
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
            r.key for r in rows if r.gold and results[r.key]["twelfth"]["action"] not in PROGRESS
        ],
        reasons={
            key: dict(Counter(results[r.key]["twelfth"]["reason"] for r in rows if r.gold == value))
            for key, value in (("positive", True), ("negative", False))
        },
    )


def paired(rows, results):
    """Paired cluster bootstrap on topics. Samples are numbers of additional correct questions."""
    ids = sorted({r.group for r in rows})
    require(len(ids) == COUNT, "businesses")
    by_topic = {k: table([r for r in rows if r.group == k], results) for k in ids}
    rng = random.Random(SEED)
    values = [x["twelfth"]["asked"] - x["eleventh"]["asked"] for x in by_topic.values()]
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


def gates(plan, main, languages, external, reg, ms, cost):
    g = plan["goals"]
    a, b = (main["arms"][k] for k in LIVE)
    ext = external["arms"]["twelfth"]

    def better(d):
        return d["arms"]["twelfth"]["asked"] > d["arms"]["eleventh"]["asked"]

    return dict(
        improved=better(main),
        zh=better(languages["zh"]),
        en=better(languages["en"]),
        proposals=b["correct"] == a["correct"] > 0,
        wrong=b["wrong"] == g["wrong"],
        unwanted=b["other_asks"] == g["unwanted"],
        support_wrong=ext["wrong"] == g["wrong"],
        support_unwanted=ext["other_asks"] == g["unwanted"],
        prior_errors=len(reg["eleventh"]["fixed"]) == 3 and len(reg["tenth"]["fixed"]) == 40,
        no_added_regression_errors=not any(x["added"] for x in reg.values()),
        calls=b["calls"] == a["calls"] and ext["calls"] == external["arms"]["eleventh"]["calls"],
        p95=ms["twelfth"]["p95_ms"] < g["p95_ms"],
        p95_with_inference=cost["twelfth"]["p95_ms"] < g["p95_ms"],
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
    selected = instances["twelfth"].selected
    require(selected == plan["selected"], "selected")
    items = catalog()
    missing = Scoped(Origin.CUSTOMER)
    others = [Scoped(o, catalog=items) for o in Origin if o != Origin.CUSTOMER]
    parts = groups()
    core = [r for k in KINDS for r in parts[k]]
    pressure = [r for k in EXTRA for r in parts[k]]
    cases = {}
    affected = {}
    for r in core + pressure:
        first, last = (data["live"][k][r.key] for k in LIVE)
        n = plan["lengths"][r.key]
        x = observe(instances["eleventh"], r, n, first, first)
        y = observe(instances["twelfth"], r, n, first, last)
        z = observe(missing, r, n, first)
        cases[r.key] = variants(r, x, y, z, instances["twelfth"], items.find(r.order))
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
    checks = gates(plan, main, languages, external, reg, ms, cost)
    return dict(
        schema="llmguard.contrast.report.v1",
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
        matched=matched(parts, cases),
        outside_by_language={
            lang: profile([r for r in pressure if r.lang == lang], cases) for lang in ("zh", "en")
        },
        outside_by_position={
            name: {
                lang: profile([r for r in parts[name] if r.lang == lang], cases)
                for lang in ("zh", "en")
            }
            for name in EXTRA
        },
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
