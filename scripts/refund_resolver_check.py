"""Rebuild all comparison arms from independent observations and compare by business."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_cooperation_check import inputs
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import check_value, slim
from scripts.refund_handoff_data import BASELINE as SIX
from scripts.refund_handoff_data import EARLIER as SIX_LOCK
from scripts.refund_handoff_data import LOCK as SEVEN_LOCK
from scripts.refund_handoff_data import TRIAL as SEVEN
from scripts.refund_handoff_data import regression as sixth
from scripts.refund_intent_data import digest
from scripts.refund_resolver import Resolver, protection
from scripts.refund_resolver_eval import (
    ARMS,
    BASELINE,
    LIVE,
    LOCK,
    MODES,
    PREVIOUS,
    REPORT,
    THIRD,
    TRIAL,
    eighth,
    groups,
    seventh,
    verified,
)
from scripts.refund_resolver_source import pool
from scripts.refund_shift_eval import require
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save


def observe(agent, r, n, reference, live=None):
    encode, embed = inputs(r, reference, n)
    actual = []

    def capture(ids):
        actual.append(len(ids))
        return embed(ids)

    d = one(agent, r, n, encode, capture)
    require(len(actual) == d["calls"] <= 1 and sum(actual) == d["tokens"] <= 128, "call accounting")
    if live is not None:
        check_value(live)
        if actual:
            d["vector"] = reference["vector"]
        d["ms"] = live["ms"]
        require(digest(d) == digest(live), "decision or vector changed " + r.key)
    return d


def compare(rs, sp, r, n, reference, *, first=None, last=None):
    prior = observe(rs.base, r, n, reference)
    old = observe(sp, r, n, reference, first)
    now = observe(rs, r, n, reference, last)
    require(
        old["calls"] == prior["calls"] >= now["calls"]
        and old["tokens"] == prior["tokens"] >= now["tokens"],
        "cost drift",
    )
    veto = protection(r.message)
    if veto:
        require(
            now["reason"] == veto and now["calls"] == 0 and now["action"] in ("review", "stop"),
            "ignored guard",
        )
    else:
        require(prior["calls"] == now["calls"], "unexpected bypass")
    base = slim(now if veto else prior)
    arms = dict(seventh=slim(prior), eighth=slim(old), rules=base)
    eligible = not veto and prior["action"] == "ask" and bool(before(r.text))
    require(eligible == ("role" in now), "classifier scope")
    for k in MODES:
        d = base
        if eligible:
            q = now["role"]["scores"][k]
            require(
                q["passed"] is (q["score"] >= q["cut"])
                and now["role"]["selected"] == rs.selected
                and now["role"]["initial"] == {k: prior[k] for k in ("action", "reason")},
                "role evidence",
            )
            if not q["passed"]:
                d = dict(base, action="review", reason="role_uncertain")
        arms[k] = d
    require(arms[rs.selected] == slim(now), "selected decision")
    for d in arms.values():
        if d["action"] in ("ask", "propose"):
            require(slim(prior) == d, "promotion")
            if d["action"] == "propose":
                require(prior["v3"]["action"] == "propose", "outside v3")
    return arms


def table(rows, records):
    def summary(k):
        z = Counter((r.gold, records[r.key][k]["action"]) for r in rows)
        pos = sum(r.gold for r in rows)
        totals = dict(
            n=len(rows),
            positive=pos,
            correct=z[True, "propose"],
            wrong=z[False, "propose"],
            asked=z[True, "ask"],
            other_asks=z[False, "ask"],
            review=z[True, "review"] + z[False, "review"],
            stop=z[True, "stop"] + z[False, "stop"],
            discard=z[True, "discard"] + z[False, "discard"],
            withdraw_asks=sum(
                r.kind == "withdraw" and records[r.key][k]["action"] == "ask" for r in rows
            ),
            missed_proposals=pos - z[True, "propose"],
            calls=sum(records[r.key][k]["calls"] for r in rows),
        )
        require(
            sum(
                totals[x]
                for x in ("correct", "wrong", "asked", "other_asks", "review", "stop", "discard")
            )
            == len(rows),
            "action coverage",
        )
        return totals

    return {a: summary(a) for a in ARMS}


def profile(rows, records):
    return dict(
        arms=table(rows, records),
        languages={k: table([r for r in rows if r.lang == k], records) for k in ("zh", "en")},
        errors={
            a: [
                r.key
                for r in rows
                if not r.gold and records[r.key][a]["action"] in ("ask", "propose")
            ]
            for a in ARMS
        },
    )


def paired(topics, mode):
    # Pair on the full bilingual business, not on paraphrases or on individual users.
    rng = random.Random(9341)
    values = [x[mode]["asked"] - x["eighth"]["asked"] for x in topics.values()]
    n = len(values)
    samples = sorted(sum(rng.choices(values, k=n)) for _ in range(10000))
    require(n == 32, "business inventory")
    return dict(
        seed=9341,
        draws=len(samples),
        delta=sum(values),
        interval=[samples[249], samples[9749]],
        wins=sum(z > 0 for z in values),
        ties=values.count(0),
        losses=sum(z < 0 for z in values),
    )


def regression(rs, sp, train):
    out = {}
    for name, trial, lock, parts in (
        ("sixth", SIX, SIX_LOCK, sixth()),
        ("seventh", SEVEN, SEVEN_LOCK, seventh()),
        ("eighth", BASELINE, PREVIOUS, eighth()),
    ):
        doc = unpack(trial)
        require(doc["plan"] == sha(lock), "earlier plan")
        old = doc["live"]["customer"] if name == "seventh" else doc["records"]
        rows = [r for part in parts.values() for r in part]
        lengths = read(lock)["lengths"]
        require(set(old) == set(lengths) == {r.key for r in rows}, "previous coverage")
        records = {r.key: compare(rs, sp, r, lengths[r.key], old[r.key]) for r in rows}
        # Earlier experiments may also have informed feature or policy design.
        trained = [r.key for r in rows if r.key in train]
        changes = {k: d for k, d in records.items() if d["eighth"] != d[rs.selected]}
        out[name] = dict(
            trial=sha(trial), prior_fit_ids=trained, results=profile(rows, records), changes=changes
        )
    return out


def checks(plan, full, cohorts, ms):
    goal = plan["goals"]
    key = plan["selected"]
    a, b, c = (full[k] for k in ("seventh", "eighth", key))
    direct = cohorts["direct"]["arms"]
    return dict(
        retained=c["asked"] >= a["asked"] * goal["keep"] > 0,
        improved=c["asked"] > b["asked"],
        third_party=sum(cohorts[k]["arms"][key]["other_asks"] for k in THIRD) == goal["unwanted"],
        withdrawal=c["withdraw_asks"] == goal["unwanted"],
        wrong=c["wrong"] == goal["wrong"],
        direct=direct[key]["correct"] == direct["seventh"]["correct"] > 0,
        all_proposals=c["correct"] == a["correct"] > 0,
        cost=c["calls"] <= b["calls"],
        latency=ms["ninth"]["p95_ms"] < goal["p95_ms"],
    )


def summarize(data):
    plan = verified()
    lengths = plan["lengths"]
    require(
        data["plan"] == sha(LOCK)
        and data["runs"]
        and set(data["live"]) == set(LIVE)
        and all(set(rows) == set(lengths) for rows in data["live"].values()),
        "coverage",
    )
    for stats in data["runs"].values():
        runtime(stats)
    for broken in data["interruptions"]:
        arm, k = broken["key"].split("/")
        d = broken["interrupted"]
        require(
            broken["plan"] == data["plan"]
            and arm in LIVE
            and broken["errors"]
            and d["calls"] == 1
            and d["tokens"] == lengths[k]
            and d["action"] == "review"
            and d["reason"] == "model_failure",
            "interruption",
        )
    rs = Resolver(Origin.CUSTOMER)
    sp = SpeakerAgent(Origin.CUSTOMER)
    require(plan["selected"] == rs.selected, "selection")
    others = [Resolver(e) for e in Origin if e != Origin.CUSTOMER]
    parts = groups()
    rows = [r for part in parts.values() for r in part]
    records = {}
    for r in rows:
        first, last = (data["live"][k][r.key] for k in LIVE)
        n = lengths[r.key]
        records[r.key] = compare(rs, sp, r, n, first, first=first, last=last)
        for agent in others:
            require(
                slim(one(agent, r, n, unexpected, unexpected))
                == dict(action="review", reason="unverified_channel", calls=0, tokens=0),
                "source spoofing",
            )
    overall = profile(rows, records)
    cohorts = {k: profile(part, records) for k, part in parts.items()}
    topics = {
        g: table([r for r in rows if r.group == g], records)
        for g in sorted({r.group for r in rows})
    }
    ms = {k: latency([x["ms"] for x in rec.values()]) for k, rec in data["live"].items()}
    cost = {
        k: latency([x["ms"] for x in rec.values() if x["calls"]]) for k, rec in data["live"].items()
    }
    gates = checks(plan, overall["arms"], cohorts, ms)
    return dict(
        schema="llmguard.resolver.report.v1",
        plan=sha(LOCK),
        trial=digest(data),
        selected=rs.selected,
        checks=gates,
        passes=all(gates.values()),
        overall=overall,
        latency=ms,
        calls_ms=cost,
        groups=cohorts,
        topics=topics,
        paired=paired(topics, rs.selected),
        non_direct=len(rows) * len(others),
        interruptions=len(data["interruptions"]),
        cases=records,
        regression=regression(rs, sp, {r.key for r in pool(True)[0]["train"]}),
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    result = summarize(unpack(trial))
    if write:
        save(report, result)
    require(digest(result) == digest(read(report)), "report mismatch")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    doc = verify(a.trial, a.report, write=a.save)
    print(doc["checks"], doc["latency"], doc["paired"])
    for k, v in doc["overall"]["arms"].items():
        print(k, v, doc["overall"]["errors"][k][:6])
