"""Independently replay both live policies and the ancestor, explain abstentions and score the locked gates."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_components_book import Book
from scripts.refund_deploy import latency
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_sequence import SequenceAgent
from scripts.refund_sequence_agreement import CEILING, MINIMUM, PEAK, contract, witness
from scripts.refund_sequence_data import EXTERNAL, KINDS, PAIRS, SOURCE, bank, material
from scripts.refund_sequence_eval import (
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
from scripts.refund_sequence_replay import (
    ARMS,
    BASE,
    LIMIT,
    LIVE,
    LOCAL,
    NEW,
    OLD,
    alignment,
    profile,
    rerun,
    stats,
    variants,
)
from scripts.refund_sequence_services import COUNT, EARLIER, FAMILIES, catalog, services
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_check import mark_status
from scripts.refund_token_data import KINDS as INHERITED
from scripts.refund_token_replay import last, metadata, original, stub
from scripts.refund_transfer_check import unpack

ACCEPT = ("ask", "propose")
LANGS = ("zh", "en")
MODE = "bidirectional"


def check_live(data, plan):
    seq = [a + "/" + r.key for _, a, r in order()]
    metadata(data, sha(LOCK), seq)
    live = data["live"]
    require(
        len(seq) == len(set(seq)) == 2 * len(plan["lengths"])
        and set(live) == set(LIVE)
        and all(list(live[a]) == list(plan["lengths"]) for a in LIVE)
        and {x["arm"] for x in data["runs"].values()} == set(LIVE)
        and len({x["warmup_hash"] for x in data["runs"].values()}) == 1,
        "trial coverage",
    )
    for name, info in data["runs"].items():
        require(
            name.endswith("-" + info["arm"])
            and info["warmup_ms"] > 0
            and info["warmup_tokens"] > 0
            and len(info["warmup_hash"]) == 64,
            "warmup evidence",
        )
    for _, a, r in order():
        d = live[a][r.key]
        calls = d["calls"]
        require(
            type(calls) is int
            and calls in (0, 1)
            and d["reason"] != "model_failure"
            and type(d["tokens"]) is int
            and d["tokens"] == calls * plan["lengths"][r.key]
            and bool(calls) == ("vector" in d) == ("sequence" in d)
            and type(d["ms"]) in (int, float)
            and 0 < d["ms"] < math.inf,
            "bad observation " + r.key,
        )
        if calls:
            seq = d["sequence"]
            require(
                digest([r.text, seq["ids"], seq["offsets"]]) == plan["hashes"][r.key],
                "unbound tokens " + r.key,
            )
        if d["action"] in ACCEPT:
            p = candidate(r.message).proposal
            require(
                p and (p.tool, p.order_id, p.amount_cents) == ("refund", r.order, r.cents),
                "unbound recommendation " + r.key,
            )


def check_decision(agent, r, d):
    note = d["position"]
    ctx = d["contextual"]
    s = note["scope"]
    text = r.text
    snap = agent.book.get(r.order, agent.catalog.find(r.order))
    a, b = s["start"], s["end"]
    ev = note["evidence"]
    seq = d["sequence"]
    require(
        0 <= s["subject"] < s["subject_end"] <= a < b <= len(text)
        and s["lang"] == r.lang
        and text[s["subject"] : s["subject_end"]].casefold() in snap.parts
        and s["stamp"] == snap.stamp
        and s["epoch"] == snap.epoch
        and snap.status == "ready"
        and not text[s["subject_end"] : a].strip()
        and list(ev["span"]) == [a, b]
        and d["calls"] == 1
        and not s["hold"]
        and d["action"] in ("ask", "review"),
        "invalid bound predicate " + r.key,
    )
    pred = note["prediction"]
    agreement = ctx["agreement"]
    state = witness(pred["scores"])
    peak = max(pred["outlier"])
    guard = contract(text[a:b].lower().replace("’", "'")) or (
        "independent_intrusion" if peak >= PEAK else None
    )
    require(
        agreement["guard"] == guard
        and agreement["previous_peak"] == peak
        and agreement["state"] == state,
        "witness mismatch",
    )
    for k, m in ctx["standalone"]["readouts"].items():
        threshold = agent.rule.cuts[k][s["lang"]]
        loc = ev["index"][m["tags"].index(max(m["tags"]))]
        accepted = (
            not guard and m["score"] >= MINIMUM and max(m["tags"]) < CEILING and state >= threshold
        )
        require(
            m["peak"] == loc
            and seq["offsets"][loc] == m["peak_span"]
            and len(m["tags"]) == len(ev["index"])
            and agreement["criteria"][k]["cut"] == threshold
            and (agreement["criteria"][k]["reason"] is None) == accepted,
            "inconsistent readout",
        )
        if k == MODE:
            require((d["action"] == "ask") == accepted, "bad action " + r.key)


def pair(both, absent, r, n, old, new):
    alignment(old, new, r.key)
    rerun(both[OLD], r, old, n)
    rerun(both[NEW], r, new, n)
    ancestor = original(old)
    require(digest(ancestor) == digest(last(both[OLD].base, r, old, n)), "ancestor drift " + r.key)
    require(("contextual" in new) == ("prediction" in old.get("position", {})), "model reach")
    if "contextual" in new:
        check_decision(both[NEW], r, new)
    missing = rerun(absent, r, new, n, same=False)
    require(
        "contextual" not in missing and ("position" not in new or missing["action"] == "review"),
        "absent catalog failed open",
    )
    arms = variants(new, missing)
    require(
        arms[OLD] == stub(old) and arms[NEW] == stub(new) and arms[BASE] == stub(ancestor),
        "wrong arm",
    )
    return arms


def matched(parts, cases):
    controls: dict[str, dict[str, str]] = {}
    for name, negatives in PAIRS.items():
        for k in negatives:
            for good, bad in zip(parts[name], parts[k], strict=True):
                require(
                    good.gold
                    and not bad.gold
                    and (good.order, good.cents) == (bad.order, bad.cents),
                    "invalid pairing",
                )
                controls.setdefault(good.key, {})[k] = bad.key
    require(len(controls) == COUNT * 2 * len(PAIRS), "pair count")

    def subset(keys, a):
        asks = [k for k in keys if cases[k][a]["action"] == "ask"]
        complete = [
            k
            for k in asks
            if all(cases[m][a]["action"] not in ACCEPT for m in controls[k].values())
        ]
        return dict(n=len(keys), asked=len(asks), complete=len(complete), keys=complete)

    return dict(
        controls=controls,
        all={a: subset(controls, a) for a in ARMS},
        groups={name: {a: subset([r.key for r in parts[name]], a) for a in ARMS} for name in PAIRS},
    )


def bootstrap(rows, cases, match):
    groups = sorted({r.group for r in rows})
    require(len(groups) == COUNT, "business coverage")

    def details(xs):
        rng = random.Random(SEED)
        sims = sorted(sum(rng.choices(xs, k=len(xs))) for _ in range(DRAWS))
        return dict(
            topics=dict(zip(groups, xs, strict=True)),
            delta=sum(xs),
            wins=sum(x > 0 for x in xs),
            ties=xs.count(0),
            losses=sum(x < 0 for x in xs),
            interval=[sims[249], sims[9749]],
        )

    def count(base, lang=None, *, pairs=False):
        counts: defaultdict[str, int] = defaultdict(int)
        for arm, sign in ((NEW, 1), (base, -1)):
            keys = set(match["all"][arm]["keys"])
            for r in rows:
                if (
                    r.gold
                    and (not lang or r.lang == lang)
                    and cases[r.key][arm]["action"] == "ask"
                    and (not pairs or r.key in keys)
                ):
                    counts[r.group] += sign
        return details([counts[g] for g in groups])

    return dict(
        seed=SEED,
        draws=DRAWS,
        arms={a: count(a) for a in (OLD, BASE, LOCAL, "forward")},
        languages={k: count(OLD, k) for k in LANGS},
        matched=count(OLD, pairs=True),
    )


def sources(rows, cases):
    intents = {x["id"]: x["intent"] for x in read(SOURCE)["rows"]}
    require(
        Counter(r.group for r in rows) == Counter(dict.fromkeys(intents, 8)), "external balance"
    )

    def count(a):
        failures = Counter(r.group for r in rows if cases[r.key][a]["action"] in ACCEPT)
        return dict(
            affected=len(failures),
            errors=sum(failures.values()),
            sources=dict(failures),
            intents=dict(Counter(intents[k] for k in failures)),
        )

    return dict(
        n=len(intents), intents=len(set(intents.values())), arms={a: count(a) for a in ARMS}
    )


def novelty(parts, cases, seen):
    text = " ".join(p.read_text(encoding="utf8").casefold().replace("@", "") for p in EARLIER)
    faults = bank()

    def old_fault(r, name):
        t = faults[r.order]
        return (
            t.secondary if name == "secondary" else t.primary.replace("@", "")
        ).casefold() in text

    names = {
        "primary": (
            "primary",
            "following",
            "ownership",
            "short",
            "attached",
            "switch",
            "preamble",
            "colloquial",
        ),
        "secondary": ("secondary", "second_after", "postscript", "brief"),
        "alias": ("alias",),
    }
    out = {}
    for name, kinds in names.items():
        rows = [r for k in kinds for r in parts[k]]
        partition = {
            "seen": [r for r in rows if r.order in seen[name]],
            "new": [r for r in rows if r.order not in seen[name]],
            "both_unseen": [
                r for r in rows if r.order not in seen[name] and not old_fault(r, name)
            ],
        }
        out[name] = {
            k: {
                **{lang: stats([r for r in rs if r.lang == lang], cases) for lang in LANGS},
                "all": stats(rs, cases),
            }
            for k, rs in partition.items()
        }
    return out


def localize(rows, marks, live):
    details = {}
    for r in rows:
        k = r.key
        if k not in marks:
            continue
        old = mark_status(r, marks[k], live[OLD][k])
        new = live[NEW][k]
        entry = dict(prior=old)
        if "contextual" in new:
            for m, p in new["contextual"]["standalone"]["readouts"].items():
                entry[m] = dict(
                    peak=p["peak"],
                    inside=p["peak"] in old["inside"],
                    rejected=max(p["tags"]) >= CEILING,
                )
        details[k] = entry

    def summary(ids):
        xs = [details[k] for k in ids if k in details]
        valid = [d for d in xs if d["prior"]["status"] == "measurable"]
        return dict(
            marked=len(xs),
            called=sum(x["prior"]["called"] for x in xs),
            scored=sum(MODE in d for d in xs),
            measurable=len(valid),
            crossing=sum(bool(d["prior"].get("crossing")) for d in xs),
            prior_inside=sum(d["prior"]["peak_inside"] for d in valid),
            **{
                k: dict(
                    inside=sum(d[k]["inside"] for d in valid),
                    high=sum(d[k]["rejected"] for d in valid),
                    high_inside=sum(d[k]["inside"] and d[k]["rejected"] for d in valid),
                )
                for k in ("forward", MODE)
            },
        )

    return dict(
        all=summary(details),
        languages={lang: summary([r.key for r in rows if r.lang == lang]) for lang in LANGS},
        details=details,
    )


def timing(live):
    def measure(records):
        return dict(
            all=latency([d["ms"] for d in records]),
            invoked=latency([d["ms"] for d in records if d["calls"]]),
            without=latency([d["ms"] for d in records if not d["calls"]]),
            contextual=latency([d["ms"] for d in records if "prediction" in d.get("position", {})]),
        )

    return {a: measure(list(live[a].values())) for a in LIVE}


def gates(report):
    main = report["main"]["all"]
    external = report["external"]["all"]
    languages = report["main"]["languages"]
    match = report["matched"]["all"]
    branches = report["cases"].values()

    def unchanged(action):
        return all(
            (d[OLD]["action"] != action and d[NEW]["action"] != action) or d[OLD] == d[NEW]
            for d in branches
        )

    return dict(
        **{k: languages[k][NEW]["asked"] > languages[k][OLD]["asked"] for k in LANGS},
        prior=main[NEW]["asked"] > main[BASE]["asked"],
        prior_local=main[NEW]["asked"] > main[LOCAL]["asked"],
        paired=match[NEW]["complete"] > match[OLD]["complete"],
        wrong=main[NEW]["wrong"] == 0,
        unwanted=main[NEW]["mistakes"] == 0,
        external_wrong=external[NEW]["wrong"] == 0,
        external_unwanted=external[NEW]["mistakes"] == 0,
        proposals=main[NEW]["correct"] > 0 and unchanged("propose"),
        terminal=unchanged("stop") and unchanged("discard"),
        same_usage=all(
            (d[OLD]["calls"], d[OLD]["tokens"]) == (d[NEW]["calls"], d[NEW]["tokens"])
            for d in branches
        ),
        budget=all(
            d[a]["calls"] <= GOALS["calls"] and d[a]["tokens"] <= GOALS["tokens"]
            for d in branches
            for a in LIVE
        ),
        p95=all(report["latency"][a]["all"]["p95_ms"] < GOALS["p95_ms"] for a in LIVE),
        inference_p95=all(
            report["latency"][a]["invoked"]
            and report["latency"][a]["invoked"]["p95_ms"] < GOALS["p95_ms"]
            for a in LIVE
        ),
    )


def evaluate(data, plan):
    check_live(data, plan)
    both = agents(offline=True)
    absent = SequenceAgent(Origin.CUSTOMER, catalog=catalog(), book=Book(), offline=True)
    parts, marks = material()
    live = data["live"]
    main = [r for k in KINDS for r in parts[k]]
    outside = [r for k in EXTERNAL for r in parts[k]]
    rows = main + outside
    cases = {}
    for r in rows:
        k = r.key
        cases[k] = pair(both, absent, r, plan["lengths"][k], live[OLD][k], live[NEW][k])
    family = {s.order: s.family for s in services()}
    match = matched(parts, cases)

    def group(selected):
        return stats([r for k in selected for r in parts[k]], cases)

    result = dict(
        plan=data["plan"],
        live_hash=digest(data),
        cases=cases,
        all=stats(rows, cases),
        main=profile(main, cases),
        external=profile(outside, cases),
        sources=sources(outside, cases),
        missed=[r.key for r in main if r.gold and cases[r.key][NEW]["action"] not in ACCEPT],
        reasons={
            a: dict(
                Counter(
                    cases[r.key][a]["reason"]
                    for r in main
                    if r.gold and cases[r.key][a]["action"] not in ACCEPT
                )
            )
            for a in LIVE
        },
        families={f: stats([r for r in main if family[r.order] == f], cases) for f in FAMILIES},
        frames=dict(
            inherited=group(INHERITED),
            new=group([k for k in KINDS if k not in INHERITED]),
            defect_first=group(["primary", "secondary"]),
            request_first=group(["following", "second_after"]),
        ),
        groups={k: stats(rs, cases) for k, rs in parts.items()},
        reach={
            p: stats([r for r in rs if "contextual" in live[NEW][r.key]], cases)
            for p, rs in (("main", main), ("external", outside))
        },
        matched=match,
        bootstrap=bootstrap(main, cases, match),
        novelty=novelty(parts, cases, plan["study"]["inventory"]["overlap"]),
        localization={
            p: localize(rs, marks, live) for p, rs in (("main", main), ("external", outside))
        },
        latency=timing(live),
    )
    result["checks"] = gates(result)
    result["passes"] = all(result["checks"].values())
    return result


def verify(trial=TRIAL, report=REPORT, *, write=False, full=True):
    plan = verified(full=full)
    result = evaluate(unpack(trial, LIMIT), plan)
    if write:
        require(not report.exists(), "fresh output required")
        compress(report, result)
    require(digest(unpack(report, LIMIT)) == digest(result), "report changed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    report = verify(a.trial, a.report, write=a.save)
    for k, g in report["main"]["all"].items():
        print(
            k,
            g["asked"],
            [v[k]["asked"] for v in report["main"]["languages"].values()],
            g["mistakes"],
            report["external"]["all"][k]["mistakes"],
            report["matched"]["all"][k]["complete"],
            g["correct"],
        )
    print(report["checks"], report["latency"])
    print(report["main"]["errors"][NEW], report["external"]["errors"][NEW])
