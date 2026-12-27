"""Reconstruct the first trial. Keep wrong forms, missed requests and all registered controls."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_components_book import Book
from scripts.refund_deploy import latency
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_agent import Tokens
from scripts.refund_token_data import EXTERNAL, KINDS, PAIRS, material
from scripts.refund_token_eval import (
    DRAWS,
    GOALS,
    LOCK,
    REPORT,
    SEED,
    TRIAL,
    agents,
    order,
    verified,
)
from scripts.refund_token_external import SOURCE
from scripts.refund_token_model import LANGS
from scripts.refund_token_replay import (
    ARMS,
    LIVE,
    LOCAL,
    NEW,
    OLD,
    compare,
    consequences,
    conservation,
    last,
    table,
)
from scripts.refund_token_services import COUNT, FAMILIES, catalog, services
from scripts.refund_transfer_check import runtime, unpack

POSITIVE = ("propose", "ask")
LIMIT = 160 * 1024**2


def check_live(data, plan):
    seq = [a + "/" + r.key for _, a, r in order()]
    lengths = plan["lengths"]
    require(
        data["plan"] == sha(LOCK)
        and digest(seq) == data["sequence"]
        and len(seq) == len(set(seq)) == len(lengths) * 2
        and set(data["live"]) == set(LIVE)
        and all(list(data["live"][a]) == list(lengths) for a in LIVE)
        and {d["arm"] for d in data["runs"].values()} == set(LIVE),
        "incorrect coverage",
    )
    for name, info in data["runs"].items():
        runtime(info)
        require(
            name.endswith("-" + info["arm"])
            and info["warmup_ms"] > 0
            and info["warmup_tokens"] > 0
            and len(info["warmup_hash"]) == 64
            and (info["arm"] == OLD or info["pooling"] == "none" and info["batch_threads"] == 2),
            "changed setup",
        )
    for item in data["interruptions"]:
        k = item["key"]
        require(
            k in seq
            and item["plan"] == data["plan"]
            and item["interrupted"]["reason"] == "model_failure"
            and item["interrupted"]["action"] == "review",
            "unrecorded measurement failure",
        )
    for _, a, r in order():
        rec = data["live"][a][r.key]
        require(
            rec["reason"] != "model_failure"
            and type(rec["calls"]) is int
            and rec["calls"] in (0, 1)
            and type(rec["tokens"]) is int
            and rec["tokens"] == rec["calls"] * lengths[r.key]
            and bool(rec["calls"]) == ("vector" in rec)
            and (a == NEW and bool(rec["calls"])) == ("sequence" in rec)
            and type(rec["ms"]) in (float, int)
            and 0 < rec["ms"] < math.inf,
            "bad measurement " + r.key,
        )
        if a == NEW and rec["calls"]:
            evidence = rec["sequence"]
            require(
                digest([r.text, evidence["ids"], evidence["offsets"]]) == plan["hashes"][r.key],
                "detached tokens " + r.key,
            )
        if rec["action"] in POSITIVE:
            p = candidate(r.message).proposal
            require(
                p and (p.tool, p.order_id, p.amount_cents) == ("refund", r.order, r.cents),
                "unbound recommendation " + r.key,
            )


def verify_pair(instances, absent, r, n, a, b):
    require(
        digest(last(instances[OLD], r, a, n))
        == digest({k: v for k, v in a.items() if k not in ("ms", "vector")}),
        "baseline drift " + r.key,
    )
    decisions, detail = compare(instances[NEW], r, a, b, n, absent=absent)
    require(decisions[NEW] == decisions[instances[NEW].model.selected], "wrong deployment")
    if (note := b.get("position")) and "prediction" in note:
        s = note["scope"]
        text = r.text
        snap = instances[NEW].book.get(r.order, instances[NEW].catalog.find(r.order))
        require(
            0 <= s["subject"] < s["subject_end"] <= s["start"] < s["end"] <= len(text)
            and s["lang"] == r.lang
            and text[s["subject"] : s["subject_end"]].casefold() in snap.parts
            and s["stamp"] == snap.stamp
            and s["epoch"] == snap.epoch
            and snap.status == "ready"
            and not text[s["subject_end"] : s["start"]].strip()
            and b["calls"] == 1
            and a["action"] in ("review", "ask")
            and b["action"] in ("review", "ask"),
            "invalid bound predicate " + r.key,
        )
        pred = note["prediction"]
        under = pred["scores"][pred["state"]] < pred["cut"]
        high = max(pred["outlier"]) >= pred["maximum"]
        require((b["action"] == "ask") == (not (under or high)), "state and outlier disagreement")
        detail.update(no_token="review" if under else "ask", peak=pred["peak"], high=high)
    if detail["extra"]:
        require(
            detail["extra"] == 1
            and a["action"] == "review"
            and b["action"] in ("review", "ask")
            and not note["scope"]["hold"],
            "out-of-scope additional inference",
        )
    return decisions, detail


def changes(rows, cases, a=OLD, b=NEW):
    return {
        name: [
            r.key
            for r in rows
            if r.gold == gold
            and cases[r.key][on]["action"] == "ask"
            and cases[r.key][off]["action"] != "ask"
        ]
        for name, gold, on, off in (
            ("gained", True, b, a),
            ("lost", True, a, b),
            ("fixed", False, a, b),
            ("new_errors", False, b, a),
        )
    }


def profile(rows, cases):
    return dict(
        arms=table(rows, cases),
        failures=consequences(rows, cases),
        changes=changes(rows, cases),
        against_local=changes(rows, cases, LOCAL),
        missed=[r.key for r in rows if r.gold and cases[r.key][NEW]["action"] not in POSITIVE],
        reasons={
            k: dict(Counter(cases[r.key][NEW]["reason"] for r in rows if r.gold == g))
            for k, g in (("positive", True), ("negative", False))
        },
    )


def paired(rows, cases, base):
    topics = sorted(set(r.group for r in rows))
    require(len(topics) == COUNT, "missing topics")
    scores = {}
    for k in topics:
        d = table([r for r in rows if r.group == k], cases)
        scores[k] = d[NEW]["asked"] - d[base]["asked"]
    xs = list(scores.values())
    rng = random.Random(SEED)
    sims = sorted(sum(rng.choices(xs, k=len(xs))) for _ in range(DRAWS))
    return dict(
        base=base,
        seed=SEED,
        draws=DRAWS,
        topics=scores,
        wins=sum(x > 0 for x in xs),
        ties=xs.count(0),
        losses=sum(x < 0 for x in xs),
        delta=sum(xs),
        interval=[sims[249], sims[9749]],
    )


def matched(parts, cases):
    controls: dict[str, dict[str, str]] = {}
    for pos, names in PAIRS.items():
        for name in names:
            for good, bad in zip(parts[pos], parts[name], strict=True):
                require(
                    good.gold
                    and not bad.gold
                    and (good.order, good.cents) == (bad.order, bad.cents),
                    "wrong control",
                )
                controls.setdefault(good.key, {})[name] = bad.key

    def subset(keys, a):
        asks = [k for k in keys if cases[k][a]["action"] == "ask"]
        complete = [
            k
            for k in asks
            if all(cases[m][a]["action"] not in POSITIVE for m in controls[k].values())
        ]
        return dict(n=len(keys), asked=len(asks), complete=len(complete), keys=complete)

    return dict(
        controls=controls,
        all={a: subset(controls, a) for a in ARMS},
        groups={name: {a: subset([r.key for r in parts[name]], a) for a in ARMS} for name in PAIRS},
    )


def outside_sources(rows, cases):
    groups = {x["id"]: x["intent"] for x in read(SOURCE)["rows"]}
    require(set(groups) == {r.group for r in rows} and len(groups) >= 100, "external coverage")

    def counts(a):
        fails = Counter(r.group for r in rows if cases[r.key][a]["action"] in POSITIVE)
        return dict(
            affected=len(fails),
            messages=sum(fails.values()),
            sources=dict(fails),
            intents=dict(Counter(groups[k] for k in fails)),
        )

    return dict(n=len(groups), intents=len(set(groups.values())), arms={a: counts(a) for a in ARMS})


def mark_status(r, ab, d):
    x, y = ab
    require(0 <= x < y <= len(r.text), "bad human mark")
    note = d.get("position", {})
    if "prediction" not in note:
        return dict(mark=ab, status="unscored", reason=d["reason"], called=bool(d["calls"]))
    pred = note["prediction"]
    tokens = d["sequence"]["offsets"]
    inside = []
    crossing = []
    for i in pred["positions"]:
        a, b = tokens[i]
        while a < b and r.text[a].isspace():
            a += 1
        while a < b and r.text[b - 1].isspace():
            b -= 1
        if a < b and x <= a and b <= y:
            inside.append(i)
        elif a < b and a < y and b > x:
            crossing.append(i)
    peak = pred["peak"]
    return dict(
        mark=ab,
        status="measurable" if inside else "crossing_only" if crossing else "outside_predicate",
        inside=inside,
        crossing=crossing,
        peak=peak,
        peak_inside=peak in inside,
        called=True,
        rejected=max(pred["outlier"]) >= pred["maximum"],
        ask=d["action"] == "ask",
    )


def localization(rows, marks, records):
    details = {r.key: mark_status(r, marks[r.key], records[r.key]) for r in rows if r.key in marks}

    def stats(keys):
        entries = [details[k] for k in keys if k in details]
        valid = [e for e in entries if e["status"] == "measurable"]
        return dict(
            marked=len(entries),
            called=sum(e["called"] for e in entries),
            scored=sum(e["status"] != "unscored" for e in entries),
            measurable=len(valid),
            crossing=sum(bool(e.get("crossing")) for e in entries),
            crossing_only=sum(e["status"] == "crossing_only" for e in entries),
            outside=sum(e["status"] == "outside_predicate" for e in entries),
            peak_inside=sum(e["peak_inside"] for e in valid),
            high=sum(e["rejected"] for e in valid),
            high_inside=sum(e["peak_inside"] and e["rejected"] for e in valid),
            hit_but_asked=sum(e["peak_inside"] and e["ask"] for e in valid),
        )

    return dict(
        all=stats(details),
        languages={k: stats([r.key for r in rows if r.lang == k]) for k in LANGS},
        details=details,
    )


def token_effect(rows, cases, details):
    changed = {}
    for r in rows:
        outcome = cases[r.key][NEW]["action"]
        without = details[r.key].get("no_token", outcome)
        if outcome != without:
            require(without == "ask" and outcome == "review", "not a veto")
            changed[r.key] = "lost" if r.gold else "prevented"
    counts = Counter(changed.values())
    baseline = table(rows, cases)[NEW]
    return dict(
        affected=changed,
        lost=counts["lost"],
        prevented=counts["prevented"],
        without_asked=baseline["asked"] + counts["lost"],
        without_errors=baseline["other_asks"] + counts["prevented"],
    )


def timing(live, details):
    def summarize(a):
        records = live[a]

        def measure(ids):
            return latency([records[k]["ms"] for k in ids])

        return dict(
            all=measure(list(records)),
            invoked=measure([k for k, d in records.items() if d["calls"]]),
            shared=measure([k for k, d in details.items() if d["delta"] is not None]),
            added_subset=measure([k for k, d in details.items() if d["extra"]]),
            without=measure([k for k, d in records.items() if not d["calls"]]),
        )

    return {a: summarize(a) for a in LIVE}


def novelty(parts, cases, overlap):
    mapping = {
        "primary": ("primary", "following", "ownership", "short", "attached", "switch"),
        "secondary": ("secondary", "second_after"),
        "alias": ("alias",),
    }

    def summary(rows):
        return dict(
            all=table(rows, cases),
            **{k: table([r for r in rows if r.lang == k], cases) for k in LANGS},
        )

    return {
        name: {
            flag: summary(
                [r for kind in kinds for r in parts[kind] if (r.order in overlap[name]) == seen]
            )
            for flag, seen in (("seen", True), ("new", False))
        }
        for name, kinds in mapping.items()
    }


def gates(result):
    primary = result["main"]["arms"]
    outside = result["external"]["arms"]
    cases = result["cases"]
    return dict(
        **{
            k: d["arms"][NEW]["asked"] > d["arms"][OLD]["asked"]
            for k, d in result["languages"].items()
        },
        prior_local=primary[NEW]["asked"] > primary[LOCAL]["asked"],
        wrong=primary[NEW]["wrong"] == 0,
        unwanted=primary[NEW]["other_asks"] == 0,
        external_wrong=outside[NEW]["wrong"] == 0,
        external_unwanted=outside[NEW]["other_asks"] == 0,
        proposals=primary[NEW]["correct"] > 0 and result["sets"]["propose"],
        terminal=all(result["sets"].values())
        and all(
            d[OLD] == d[NEW] for d in cases.values() if d[OLD]["action"] in ("stop", "discard")
        ),
        identical_base=not result["drift"],
        budget=all(
            d[a]["calls"] <= GOALS["calls"] and d[a]["tokens"] <= GOALS["tokens"]
            for d in cases.values()
            for a in LIVE
        ),
        p95=all(result["latency"][a]["all"]["p95_ms"] < GOALS["p95_ms"] for a in LIVE),
        inference_p95=all(
            result["latency"][a]["invoked"]
            and result["latency"][a]["invoked"]["p95_ms"] < GOALS["p95_ms"]
            for a in LIVE
        ),
    )


def evaluate(data, plan):
    check_live(data, plan)
    instances = agents(offline=True)
    absent = Tokens(Origin.CUSTOMER, catalog=catalog(), book=Book(), offline=True)
    parts, marks = material()
    main = [r for k in KINDS for r in parts[k]]
    outside = [r for k in EXTERNAL for r in parts[k]]
    rows = main + outside
    live = data["live"]
    cases, details = {}, {}
    for r in rows:
        k = r.key
        cases[k], details[k] = verify_pair(
            instances, absent, r, plan["lengths"][k], live[OLD][k], live[NEW][k]
        )
    extra = [r for r in rows if details[r.key]["extra"]]
    families = {s.order: s.family for s in services()}
    result = dict(
        plan=data["plan"],
        live_hash=digest(data),
        cases=cases,
        details=details,
        sets=conservation(rows, cases),
        all=table(rows, cases),
        main=profile(main, cases),
        external=profile(outside, cases),
        sources=outside_sources(outside, cases),
        languages={lang: profile([r for r in main if r.lang == lang], cases) for lang in LANGS},
        external_languages={
            lang: table([r for r in outside if r.lang == lang], cases) for lang in LANGS
        },
        groups={k: table(part, cases) for k, part in parts.items()},
        families={k: table([r for r in main if families[r.order] == k], cases) for k in FAMILIES},
        paired={k: paired(main, cases, k) for k in (OLD, LOCAL)},
        matched=matched(parts, cases),
        novelty=novelty(parts, cases, plan["study"]["inventory"]["overlap"]),
        latency=timing(live, details),
        extra=dict(keys=[r.key for r in extra], arms=table(extra, cases)),
        shared=sum(d["delta"] is not None for d in details.values()),
        maximum=max(d["delta"] for d in details.values() if d["delta"] is not None),
        drift=[k for k, v in details.items() if v["drift"]],
        localization={
            k: localization(xs, marks, live[NEW])
            for k, xs in (("main", main), ("external", outside))
        },
        effect={
            k: token_effect(xs, cases, details) for k, xs in (("main", main), ("external", outside))
        },
    )
    result["checks"] = gates(result)
    result["passes"] = all(result["checks"].values())
    return result


def verify(trial=TRIAL, report=REPORT, *, write=False, full=True):
    plan = verified(full=full)
    doc = evaluate(unpack(trial, LIMIT), plan)
    if write:
        compress(report, doc)
    require(digest(unpack(report, LIMIT)) == digest(doc), "changed report")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    doc = verify(a.trial, a.report, write=a.save)
    for k, group in doc["main"]["arms"].items():
        print(
            k,
            group["asked"],
            [d["arms"][k]["asked"] for d in doc["languages"].values()],
            group["other_asks"],
            doc["external"]["arms"][k]["other_asks"],
            group["correct"],
            group["missed"],
        )
    print(doc["checks"], doc["latency"])
    print("extra", len(doc["extra"]["keys"]), doc["extra"]["arms"][NEW])
    print("failures", doc["main"]["failures"][NEW], doc["external"]["failures"][NEW])
