"""Recompute both live outcomes, each local veto, catalog comparison, and clustered estimates."""

from __future__ import annotations

import argparse
import base64
import random
from collections import Counter
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_contrast_features import signals
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_grounding_rules import tag
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import slim
from scripts.refund_intent_data import digest
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK
from scripts.refund_span import Spans, examine
from scripts.refund_span_data import COUNT, KINDS, NATURAL, PAIRS, catalog, groups
from scripts.refund_span_eval import (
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
from scripts.refund_span_external import BITEXT_GROUPS, PARALLEL, POSITIONS, short
from scripts.refund_span_features import local, support
from scripts.refund_span_fit import MODES, channel, good_vector
from scripts.refund_span_history import regression
from scripts.refund_span_rules import BOUNDARY, folded, invalid, partition
from scripts.refund_transfer_check import runtime, unpack

PROGRESS = ("ask", "propose")
EXTRA = POSITIONS + BITEXT_GROUPS
OLD, NEW = LIVE


def span_evidence(r, item, note, focus):
    """Rebuild the tagged input from the original and check the uncovered gaps."""
    masked, hits = tag(r.text, item)
    require(
        note["catalog"] == ("matched" if hits else "unmentioned" if item else "absent"), "catalog"
    )
    s = folded(masked)
    end = 0
    parts = []
    for p in note["segments"]:
        i, j = p["start"], p["end"]
        require(end <= i < j <= len(s) and BOUNDARY.fullmatch(s[end:i]), "skipped input")
        end = j
        if p["role"] == "fault":
            require(i <= p["focus"] < j, "empty focus")
            parts.append(s[p["focus"] : j])
    require(
        BOUNDARY.fullmatch(s[end:]) and (parts == [focus] if focus else not parts and hits == 1),
        "residue",
    )
    return s


def verified_decision(r, previous, span, agent, item, v):
    """Independent checks on branch selection. None of these decisions sees r.gold."""
    scores = span["scores"]
    seq = span["segments"]
    band = span["band"]
    chosen = scores[agent.selected]
    if band == "bound":
        require(item and span["catalog"] == "matched", "unbound title")
        lead = before(r.text) or r.text.replace("[id]", "").replace("[sum]", "")
        prior = agent.base.heads["paired"].score(signals(lead, item), v, "covered")
        role = agent.base.base.heads["joint"].score(lead, item, v)
        return dict(
            route="title", prior=prior, role=role, passed=prior["passed"] and role["margin"] >= 0
        )
    text = folded(tag(r.text, item)[0])
    joined = any(
        x["role"] == "fault" and y["role"] == "request" and not text[x["end"] : y["start"]].strip()
        for x, y in zip(seq, seq[1:], strict=False)
    )
    loc = scores["local"]["score"]
    both = min(scores[k]["score"] for k in ("paired", "joint"))
    if band == "named":
        return dict(route="titled_fault", passed=chosen["passed"] and loc >= 0 and both >= 0)
    if joined:
        return dict(
            route="joined",
            passed=loc >= 0 and (chosen["passed"] or (previous["action"] == "ask" and both >= 0)),
        )
    return dict(route="separate", passed=loc >= 0.15 and both >= 0.04)


def variants(r, previous, actual, absent, agent, item):
    old = slim(previous)
    new = slim(actual)
    require(
        previous.get("vector") == actual.get("vector") or not old["calls"], "inconsistent Q8 read"
    )
    require(
        old["calls"] <= new["calls"] <= 1
        and old["tokens"] <= new["tokens"] <= 128
        and absent["reason"] != "model_failure",
        "observations",
    )
    other = dict.fromkeys(ARMS, old)
    if "span" not in actual:
        if invalid(r.message):
            require(
                new == dict(action="review", reason=invalid(r.message), calls=0, tokens=0),
                "invalid input",
            )
            other = dict.fromkeys(ARMS, new)
        elif new != old:
            require(
                new["reason"] == "unbound_request"
                and new["action"] == "discard"
                and examine(previous),
                "changed outside scope " + r.key,
            )
            other = dict.fromkeys(ARMS, new)
    else:
        p = candidate(r.message).proposal
        require(
            examine(previous)
            and p
            and p.tool == "refund"
            and (p.order_id, p.amount_cents) == (r.order, r.cents),
            "invalid ticket",
        )
        for key in previous.keys() - {"ms", "action", "reason", "tokens", "calls"}:
            require(previous[key] == actual[key], "earlier layer changed")
        note, focus = partition(r.message, item)
        structural = note["hold"]
        scores = {}
        if focus is not None:
            span_evidence(r, item, note, focus)
            note.update(band=channel(note), hold=support(focus, agent.base.table))
        if not note["hold"]:
            v = PACK.unpack(base64.b64decode(actual["vector"], validate=True))
            require(new["calls"] and good_vector(v), "inference required")
            x = local(focus, agent.base.table)
            scores = {k: m.score(x, v, note["band"]) for k, m in agent.heads.items()}
            note["decision"] = verified_decision(r, old, dict(note, scores=scores), agent, item, v)
        else:
            require(new["calls"] == old["calls"], "unnecessary inference")
        require(
            actual["span"] == dict(note, initial=old, scores=scores, selected=agent.selected),
            "wrong evidence",
        )

        def change(hold=None, ok=True, *, infer=True):
            ref = new if infer else old
            if hold or not ok:
                if hold and old["action"] == "review":
                    return old
                return dict(ref, action="review", reason=hold or "span_uncertain")
            if old["action"] == "ask":
                return old
            return dict(ref, action="ask", reason="supported_span")

        other["host"] = change(structural, infer=False)
        other["support"] = change(note["hold"], infer=False)
        for k in MODES:
            other[k] = change(
                note["hold"], bool(scores and scores[k]["passed"]), infer=k != "local"
            )
        other[NEW] = change(note["hold"], bool(scores and note["decision"]["passed"]))
    other["no_catalog"] = slim(absent)
    require(other[NEW] == new and set(other) == set(ARMS), "live result " + r.key)
    for k, d in other.items():
        if k == "no_catalog":
            continue
        require(
            (old["action"] == "propose") == (d["action"] == "propose"), "proposal change " + r.key
        )
        if old["action"] in ("stop", "discard"):
            require(d["action"] == old["action"], "overridden stop " + r.key)
        if d["action"] == "ask" and old["action"] != "ask":
            require(
                examine(previous)
                and "span" in actual
                and (k in ("host", "support", "local") or d["calls"] == 1),
                "unobserved recovery",
            )
    return other


def matched(parts, results):
    pairs = {}
    for key, formats in PAIRS.items():
        for kind in formats:
            for clean, extra in zip(parts[key], parts[kind], strict=True):
                require(
                    (clean.order, clean.lang, clean.cents, clean.group)
                    == (extra.order, extra.lang, extra.cents, extra.group)
                    and clean.gold
                    and not extra.gold,
                    "pair binding",
                )
                pairs.setdefault(clean.key, {})[kind] = extra.key

    def row(arm, keys):
        def moved(k):
            return results[k][arm]["action"] in PROGRESS

        return dict(
            n=len(keys),
            kept=sum(moved(k) for k in keys),
            complete=sum(moved(k) and not any(moved(j) for j in pairs[k].values()) for k in keys),
            leaked=sum(moved(j) for k in keys for j in pairs[k].values()),
        )

    def block(rs):
        return {a: row(a, [r.key for r in rs]) for a in ARMS}

    rows = [r for k in PAIRS for r in parts[k]]
    return dict(
        controls=pairs,
        all=block(rows),
        groups={k: block(parts[k]) for k in PAIRS},
        languages={lang: block([r for r in rows if r.lang == lang]) for lang in ("zh", "en")},
        topics={
            k: block([r for r in rows if r.group == k]) for k in sorted({r.group for r in rows})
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
            and results[r.key][OLD]["action"] in before_actions
            and results[r.key][NEW]["action"] in after_actions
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
        missed=[r.key for r in rows if r.gold and results[r.key][NEW]["action"] not in PROGRESS],
        reasons={
            key: dict(Counter(results[r.key][NEW]["reason"] for r in rows if r.gold == value))
            for key, value in (("positive", True), ("negative", False))
        },
    )


def paired(rows, results):
    """Paired cluster bootstrap on topics. Samples are numbers of additional correct questions."""
    ids = sorted({r.group for r in rows})
    require(len(ids) == COUNT, "businesses")
    by_topic = {k: table([r for r in rows if r.group == k], results) for k in ids}
    rng = random.Random(SEED)
    values = [x[NEW]["asked"] - x[OLD]["asked"] for x in by_topic.values()]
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


def cost(rows, live):
    """End-to-end elapsed cost and separately the measured messages requiring one call."""
    base, new = ({r.key: live[a][r.key] for r in rows} for a in LIVE)
    extra = [k for k, v in new.items() if v["calls"] and not base[k]["calls"]]
    found = [
        r.key
        for r in rows
        if r.gold and new[r.key]["action"] == "ask" and base[r.key]["action"] == "review"
    ]
    lost = [
        r.key
        for r in rows
        if r.gold and base[r.key]["action"] == "ask" and new[r.key]["action"] != "ask"
    ]
    net = len(found) - len(lost)
    change = round(sum(new[k]["ms"] - base[k]["ms"] for k in new), 4)
    return dict(
        added_calls=len(extra),
        added_tokens=sum(new[k]["tokens"] for k in extra),
        extra_ms=latency([new[k]["ms"] for k in extra]),
        new_asks=len(found),
        lost_asks=len(lost),
        new_asks_with_new_call=sum(not base[k]["calls"] for k in found),
        calls_per_recovered=round(len(extra) / len(found), 4) if found else None,
        calls_per_net=round(len(extra) / net, 4) if net > 0 else None,
        net_decision_ms=change,
        decision_ms_per_net=round(change / net, 4) if net > 0 else None,
        total_ms={a: round(sum(live[a][r.key]["ms"] for r in rows), 4) for a in LIVE},
    )


def gates(plan, main, languages, natural, external, reg, ms, calls_ms, pairs, cases):
    g = plan["goals"]
    a, b = (main["arms"][k] for k in LIVE)
    ext = external["arms"][NEW]

    def better(group):
        return group["arms"][NEW]["asked"] > group["arms"][OLD]["asked"]

    return dict(
        improved=better(main),
        zh=better(languages["zh"]),
        en=better(languages["en"]),
        natural_zh=better(natural["zh"]),
        natural_en=better(natural["en"]),
        matched=pairs["all"][NEW]["complete"] > pairs["all"][OLD]["complete"],
        proposals=b["correct"] == a["correct"] > 0
        and all(
            (v[NEW]["action"] == "propose") == (v[OLD]["action"] == "propose")
            for v in cases.values()
        ),
        wrong=b["wrong"] == g["wrong"],
        unwanted=b["other_asks"] == g["unwanted"],
        external_wrong=ext["wrong"] == g["wrong"],
        external_unwanted=ext["other_asks"] == g["unwanted"],
        prior_errors=len(reg["twelfth"]["fixed"]) == 3,
        no_added_errors=not any(x["added"] for x in reg.values()),
        calls=all(
            v[NEW]["calls"] <= g["calls"] and v[NEW]["tokens"] <= g["tokens"]
            for v in cases.values()
        ),
        p95=ms[NEW]["p95_ms"] < g["p95_ms"],
        p95_inference=calls_ms[NEW]["p95_ms"] < g["p95_ms"],
    )


def summarize(data):
    plan = verified()
    check_live(data, plan)
    instances = agents()
    selected = instances[NEW].selected
    require(selected == plan["selected"], "selected")
    items = catalog()
    missing = Spans(Origin.CUSTOMER)
    others = [Spans(o, catalog=items) for o in Origin if o != Origin.CUSTOMER]
    parts = groups()
    core = [r for k in KINDS for r in parts[k]]
    natural = [r for k in NATURAL for r in parts[k]]
    pressure = [r for k in EXTRA for r in parts[k]]
    parallel = [r for k in POSITIONS for r in parts[k]]
    shorts = {r["id"] for r in read(PARALLEL)["rows"] if short(r)}
    live = data["live"]
    cases = {}
    affected = {}
    for r in core + pressure:
        first, last = (live[k][r.key] for k in LIVE)
        n = plan["lengths"][r.key]
        x = observe(instances[OLD], r, n, first, first)
        y = observe(instances[NEW], r, n, last, last)
        z = observe(missing, r, n, last)
        item = items.find(r.order)
        cases[r.key] = variants(r, x, y, z, instances[NEW], item)
        if y["action"] != z["action"]:
            require(
                item
                and tag(r.text, item)[1]
                and (
                    y.get("grounding", {}).get("scope", {}).get("catalog") == "matched"
                    or y.get("span", {}).get("catalog") == "matched"
                ),
                "ungrounded change",
            )
            affected[r.key] = dict(positive=r.gold, with_item=slim(y), without=slim(z))
        for other in others:
            require(
                slim(one(other, r, n, unexpected, unexpected))
                == dict(action="review", reason="unverified_channel", calls=0, tokens=0),
                "channel",
            )
    require(len(cases) == len(plan["lengths"]), "inventory")

    def language(rows):
        return {k: profile([r for r in rows if r.lang == k], cases) for k in ("zh", "en")}

    main = profile(core, cases)
    languages = language(core)
    nat = language(natural)
    external = profile(pressure, cases)
    pairs = matched(parts, cases)
    reg = regression()
    ms = {a: latency([x["ms"] for x in rec.values()]) for a, rec in live.items()}
    calls_ms = {
        a: latency([x["ms"] for x in rec.values() if x["calls"]]) for a, rec in live.items()
    }
    checks = gates(plan, main, languages, nat, external, reg, ms, calls_ms, pairs, cases)
    return dict(
        schema="llmguard.span.report.v1",
        plan=sha(LOCK),
        trial=digest(data),
        selected=selected,
        checks=checks,
        passes=all(checks.values()),
        main=main,
        languages=languages,
        natural=nat,
        external=external,
        paired=paired(core, cases),
        paired_natural=paired(natural, cases),
        matched=pairs,
        outside_by_position={name: language(parts[name]) for name in EXTRA},
        outside_by_language=language(pressure),
        short=profile([r for r in parallel if r.group in shorts], cases),
        parallel=profile(parallel, cases),
        catalog_changes=affected,
        groups={k: profile(rows, cases) for k, rows in parts.items()},
        latency=ms,
        calls_ms=calls_ms,
        cost={
            k: cost(rows, live)
            for k, rows in (
                ("all", core + pressure),
                ("main", core),
                ("natural", natural),
                ("external", pressure),
            )
        },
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
