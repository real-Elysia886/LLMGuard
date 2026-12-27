"""Verify the two live observations and reconstruct the registered catalogue ablations."""

from __future__ import annotations

import argparse
import base64
import random
from collections import Counter
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_components import Components, eligible
from scripts.refund_components_assertion import assertion
from scripts.refund_components_book import locate
from scripts.refund_components_consensus import MODEL, adjust, risk, threshold
from scripts.refund_components_data import EXTERNAL, KINDS, NATURAL, PAIRS, groups
from scripts.refund_components_eval import (
    ARMS,
    DRAWS,
    LIVE,
    LOCK,
    MODES,
    REPORT,
    SEED,
    TRIAL,
    agents,
    order,
    verified,
)
from scripts.refund_components_external import SOURCE, short
from scripts.refund_components_history import ARCHIVE
from scripts.refund_components_services import CONFIGS, COUNT, FAMILIES, book, catalog, services
from scripts.refund_components_state import features
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import slim
from scripts.refund_intent_data import digest
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK
from scripts.refund_span_check import span_evidence
from scripts.refund_span_features import support
from scripts.refund_span_fit import channel, good_vector
from scripts.refund_span_rules import partition
from scripts.refund_transfer_check import runtime, unpack

OLD, NEW = LIVE
PROGRESS = ("ask", "propose")
FAIL_CLOSED = ("absent", "stale", "mismatch", "conflict")
LANGS = ("zh", "en")


def check_live(data, plan):
    seq = [arm + "/" + r.key for _, arm, r in order()]
    lengths = plan["lengths"]
    require(
        data["plan"] == sha(LOCK)
        and data["sequence"] == digest(seq)
        and len(seq) == len(set(seq)) == len(lengths) * 2
        and set(data["live"]) == set(LIVE)
        and all(set(x) == set(lengths) for x in data["live"].values())
        and data["runs"],
        "plan or coverage",
    )
    for stats in data["runs"].values():
        runtime(stats)
    for entry in data["interruptions"]:
        arm, key = entry["key"].split("/")
        x = entry["interrupted"]
        require(
            entry["plan"] == data["plan"]
            and arm in LIVE
            and entry["errors"]
            and x == dict(action="review", reason="model_failure", calls=1, tokens=lengths[key]),
            "interruption",
        )
    for key in lengths:
        x, y = (data["live"][a][key] for a in LIVE)
        require(
            x["calls"] == y["calls"]
            and x["tokens"] == y["tokens"]
            and x.get("vector") == y.get("vector")
            and (x["calls"] == 1) == ("vector" in y)
            and x["reason"] != "model_failure"
            and y["reason"] != "model_failure",
            "unequal read " + key,
        )


def rebuild(agent, doc, r, initial, result, mode):
    """Reconstruct evidence and validate that the host alone controls the scope."""
    p = candidate(r.message).proposal
    require(
        p and (p.tool, p.order_id, p.amount_cents) == ("refund", r.order, r.cents), "unbound ticket"
    )
    title = agent.catalog.find(r.order)
    note, focus = partition(r.message, title)
    table = agent.base.base.table
    require(focus and not note["hold"] and not support(focus, table), "unparsed")
    span_evidence(r, title, note, focus)
    lang = channel(note)
    require(
        lang == r.lang and lang in LANGS and initial["span"]["segments"] == note["segments"],
        "wrong segment",
    )
    snapshot = agent.book.get(r.order, title)
    require(snapshot.status == (mode if mode in FAIL_CLOSED else "ready"), "cache state")
    match = locate(snapshot, focus, lang)
    v = PACK.unpack(base64.b64decode(initial["vector"], validate=True))
    require(good_vector(v), "bad vector")
    scores = dict(sentence=agent.heads["sentence"].score([0] * 167, v, lang))
    reason = match["hold"]
    metadata = {}
    if not reason:
        start, end, at = (match[k] for k in ("start", "end", "predicate"))
        require(
            focus[start:end] == match["part"] in snapshot.parts
            and 0 <= start < end <= at < len(focus)
            and not focus[end:at].strip(),
            "unsupported subject",
        )
        tail = focus[at:]
        band = risk(tail)
        reason = assertion(tail, lang, table)
        metadata = dict(polarity=band, screen=reason)
        values = features(tail, table)
        for k in MODES:
            if k != "sentence":
                scores[k] = adjust(
                    agent.heads[k].score(values, v, lang), threshold(doc, k, lang, band)
                )
        if not reason and not scores[doc["selected"]]["passed"]:
            reason = "predicate_uncertain"
    expected = dict(
        initial={k: initial[k] for k in ("action", "reason")},
        status=snapshot.status,
        epoch=snapshot.epoch,
        stamp=snapshot.stamp,
        match=match,
        lang=lang,
        selected=doc["selected"],
        scores=scores,
        **metadata,
        action="review" if reason else "ask",
        reason=reason or "confirmed_part",
    )
    require(
        digest(expected) == digest(result["component"])
        and slim(result)
        == dict(slim(initial), action=expected["action"], reason=expected["reason"]),
        "changed evidence " + r.key,
    )
    if mode in FAIL_CLOSED:
        require(
            result["action"] == "review" and result["reason"] == "parts_" + mode,
            "untrusted inventory",
        )
    return expected


def variants(r, n, initial, after, agent, others, model):
    prior = slim(initial)
    result = dict.fromkeys(ARMS, prior)
    entered = eligible(initial)
    shared = {k: v for k, v in after.items() if k not in ("component", "ms", "action", "reason")}
    require(
        digest(shared)
        == digest({k: v for k, v in initial.items() if k not in ("ms", "action", "reason")})
        and ("component" in after) == entered,
        "scope " + r.key,
    )
    if not entered:
        require(prior == slim(after), "changed protected decision")
        return result
    e = rebuild(agent, model, r, initial, after, "ready")
    result[NEW] = slim(after)
    host_hold = e["match"]["hold"] or e["screen"]

    def vote(why):
        return dict(prior, action="review" if why else "ask", reason=why or "supported")

    result["host"] = vote(host_hold)
    for key in MODES:
        reason = None if key == "sentence" else host_hold
        if not reason and not e["scores"][key]["passed"]:
            reason = "below_cut"
        result[key] = vote(reason)
    require(result[model["selected"]]["action"] == after["action"], "readout mismatch")
    for name, other in others.items():
        d = observe(other, r, n, after)
        rebuild(other, model, r, initial, d, name)
        result[name] = slim(d)
    return result


def table(rows, cases):
    out = {}
    positives = sum(r.gold for r in rows)
    for a in ARMS:
        pairs = [(r, cases[r.key][a]) for r in rows]
        tally = Counter((r.gold, x["action"]) for r, x in pairs)
        require(
            all(k in ("ask", "propose", "review", "stop", "discard") for _, k in tally),
            "invalid action",
        )
        out[a] = dict(
            n=len(rows),
            positive=positives,
            negative=len(rows) - positives,
            asked=tally[True, "ask"],
            correct=tally[True, "propose"],
            wrong=tally[False, "propose"],
            other_asks=tally[False, "ask"],
            missed=positives - tally[True, "ask"] - tally[True, "propose"],
            calls=sum(x["calls"] for _, x in pairs),
            tokens=sum(x["tokens"] for _, x in pairs),
            **{k: tally[True, k] + tally[False, k] for k in ("stop", "discard", "review")},
        )
    return out


def changes(rows, cases, old=OLD, new=NEW):
    def changed(r, src, dst):
        d = cases[r.key]
        return d[src]["action"] not in PROGRESS and d[dst]["action"] in PROGRESS

    return {
        k: [r.key for r in rows if r.gold == positive and changed(r, a, b)]
        for k, positive, a, b in (
            ("new_asks", True, old, new),
            ("lost_asks", True, new, old),
            ("new_errors", False, old, new),
            ("fixed", False, new, old),
        )
    }


def profile(rows, cases):
    failures = {
        a: [r.key for r in rows if not r.gold and cases[r.key][a]["action"] in PROGRESS]
        for a in ARMS
    }
    return dict(
        arms=table(rows, cases),
        changes=changes(rows, cases),
        failures=failures,
        missed=[r.key for r in rows if r.gold and cases[r.key][NEW]["action"] not in PROGRESS],
        reasons={
            k: dict(Counter(cases[r.key][NEW]["reason"] for r in rows if r.gold == p))
            for k, p in (("positive", True), ("negative", False))
        },
    )


def paired(rows, cases):
    ids = sorted({r.group for r in rows})
    require(len(ids) == COUNT, "business count")
    values = {}
    for topic in ids:
        t = table([r for r in rows if r.group == topic], cases)
        values[topic] = t[NEW]["asked"] - t[OLD]["asked"]
    rng = random.Random(SEED)
    xs = list(values.values())
    sims = sorted(sum(rng.choices(xs, k=len(xs))) for _ in range(DRAWS))
    return dict(
        delta=sum(xs),
        wins=sum(x > 0 for x in xs),
        ties=xs.count(0),
        losses=sum(x < 0 for x in xs),
        interval=[sims[249], sims[9749]],
        seed=SEED,
        draws=DRAWS,
        topics=values,
    )


def paired_controls(parts, cases):
    mapping: dict[str, dict[str, str]] = {}
    for k, kinds in PAIRS.items():
        for kind in kinds:
            for pos, neg in zip(parts[k], parts[kind], strict=True):
                require(
                    pos.gold and not neg.gold and pos.order == neg.order and pos.cents == neg.cents,
                    "control",
                )
                mapping.setdefault(pos.key, {})[kind] = neg.key

    def measure(keys, a):
        included = [k for k in keys if cases[k][a]["action"] == "ask"]
        complete = [
            k
            for k in included
            if all(cases[n][a]["action"] not in PROGRESS for n in mapping[k].values())
        ]
        return dict(n=len(keys), kept=len(included), complete=len(complete), keys=complete)

    return dict(
        controls=mapping,
        all={a: measure(mapping, a) for a in ARMS},
        groups={k: {a: measure([r.key for r in parts[k]], a) for a in ARMS} for k in PAIRS},
    )


def gates(main, languages, outside, cases, ms, calls_ms, g):
    def safe(data, key, target):
        return data["arms"][NEW][key] == target

    return dict(
        **{
            lang: data["arms"][NEW]["asked"] > data["arms"][OLD]["asked"]
            for lang, data in languages.items()
        },
        proposals=main["arms"][NEW]["correct"] > 0
        and all(
            (d[OLD]["action"] == "propose") == (d[NEW]["action"] == "propose")
            for d in cases.values()
        ),
        terminal=all(
            d[OLD] == d[NEW] for d in cases.values() if d[OLD]["action"] in ("discard", "stop")
        ),
        wrong=safe(main, "wrong", g["wrong"]),
        unwanted=safe(main, "other_asks", g["unwanted"]),
        external_wrong=safe(outside, "wrong", g["wrong"]),
        external_unwanted=safe(outside, "other_asks", g["unwanted"]),
        budget=all(
            d[a]["calls"] <= g["calls"] and d[a]["tokens"] <= g["tokens"]
            for d in cases.values()
            for a in LIVE
        ),
        p95=all(ms[a]["p95_ms"] < g["p95_ms"] for a in LIVE),
        inference_p95=all(calls_ms[a] and calls_ms[a]["p95_ms"] < g["p95_ms"] for a in LIVE),
    )


def summarize(data):
    plan = verified()
    check_live(data, plan)
    instances = agents()
    model = read(MODEL)
    require(
        instances[NEW].selected == plan["selected"] == model["selected"]
        and instances[NEW].strategy == plan["strategy"],
        "strategy",
    )
    others = {k: Components(Origin.CUSTOMER, catalog=catalog(), book=book(k)) for k in CONFIGS[1:]}
    channels = [
        Components(o, catalog=catalog(), book=book()) for o in Origin if o is not Origin.CUSTOMER
    ]
    parts = groups()
    core = [r for k in KINDS for r in parts[k]]
    outside = [r for k in EXTERNAL for r in parts[k]]
    natural = [r for k in NATURAL for r in parts[k]]
    all_rows = core + outside
    live = data["live"]
    cases = {}
    for r in all_rows:
        n = plan["lengths"][r.key]
        x, y = [observe(instances[a], r, n, live[a][r.key], live[a][r.key]) for a in LIVE]
        cases[r.key] = variants(r, n, x, y, instances[NEW], others, model)
        for other in channels:
            require(
                slim(one(other, r, n, unexpected, unexpected))
                == dict(action="review", reason="unverified_channel", calls=0, tokens=0),
                "origin",
            )
    require(len(cases) == len(plan["lengths"]), "missing records")

    def by_language(rows):
        return {lang: profile([r for r in rows if r.lang == lang], cases) for lang in LANGS}

    main = profile(core, cases)
    languages = by_language(core)
    ext = profile(outside, cases)
    ms = {a: latency([x["ms"] for x in live[a].values()]) for a in LIVE}
    infer = {a: latency([x["ms"] for x in live[a].values() if x["calls"]]) for a in LIVE}
    checks = gates(main, languages, ext, cases, ms, infer, plan["goals"])
    family = {s.order: s.family for s in services()}
    source = read(SOURCE)
    short_ids = {x["id"] for x in source["rows"] if short(x)}
    touched = [r for r in all_rows if "component" in live[NEW][r.key]]
    located = [r for r in touched if not live[NEW][r.key]["component"]["match"]["hold"]]
    covered = [r for r in located if not live[NEW][r.key]["component"]["screen"]]
    return dict(
        schema="llmguard.components.report.v1",
        plan=sha(LOCK),
        trial=digest(data),
        checks=checks,
        passes=all(checks.values()),
        main=main,
        languages=languages,
        natural=by_language(natural),
        external=ext,
        external_by_language=by_language(outside),
        affected_ids={
            a: sorted({r.group for r in outside if cases[r.key][a]["action"] in PROGRESS})
            for a in ARMS
        },
        short=profile([r for r in outside if r.group in short_ids], cases),
        groups={k: profile(rows, cases) for k, rows in parts.items()},
        families={f: profile([r for r in core if family[r.order] == f], cases) for f in FAMILIES},
        matched=paired_controls(parts, cases),
        paired=paired(core, cases),
        paired_natural=paired(natural, cases),
        paired_languages={
            lang: paired([r for r in core if r.lang == lang], cases) for lang in LANGS
        },
        inventory_effect={
            k: changes(core, cases, NEW, k)
            for k in ("host", "sentence", "local", "paired", *CONFIGS[1:])
        },
        stages={
            k: profile(rows, cases)
            for k, rows in (("eligible", touched), ("located", located), ("screened", covered))
        },
        latency=ms,
        calls_ms=infer,
        interruptions=len(data["interruptions"]),
        non_direct=len(cases) * len(channels),
        totals_ms={a: round(sum(d["ms"] for d in live[a].values()), 4) for a in LIVE},
        regression={k: t["summary"] for k, t in unpack(ARCHIVE).items()},
        cases=cases,
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    result = summarize(unpack(trial))
    if write:
        compress(report, result)
    require(digest(result) == digest(unpack(report)), "changed report")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    doc = verify(a.trial, a.report, write=a.save)
    print(doc["checks"], doc["latency"], doc["calls_ms"])
    print({k: v for k, v in doc["paired"].items() if k != "topics"})
    for k, v in doc["main"]["arms"].items():
        print(
            k, v["asked"], v["correct"], v["other_asks"], doc["external"]["arms"][k]["other_asks"]
        )
