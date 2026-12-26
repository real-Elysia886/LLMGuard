"""Reconstruct all five choices and the cost of each lost or avoided question."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_cooperation_check import inputs, profile, table
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_check import check_value
from scripts.refund_handoff_data import BASELINE, EARLIER
from scripts.refund_handoff_data import LOCK as PREVIOUS
from scripts.refund_handoff_data import TRIAL as PREVIOUS_TRIAL
from scripts.refund_handoff_data import groups as seventh
from scripts.refund_handoff_data import regression as sixth
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_speaker_eval import ARMS, LOCK, REPORT, TRIAL, groups, verified
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save


def reconstruct(r, current, prior, selected):
    initial = {k: prior[k] for k in ("action", "reason")}
    arms = {k: initial for k in ARMS}
    require(
        prior["calls"] == current["calls"] and prior["tokens"] == current["tokens"], "added cost"
    )
    eligible = prior["action"] == "ask" and bool(before(r.text))
    require(eligible == ("speaker" in current), "attribution coverage " + r.key)
    if eligible:
        block = current["speaker"]
        require(
            block["initial"] == initial
            and block["selected"] == selected
            and set(block["accepted"]) == set(ARMS) - {"seventh"},
            "baseline evidence",
        )
        for k, passed in block["accepted"].items():
            value = block["scores"][selected if k == "pooled" else k]
            cut = block["pooled_cut"] if k == "pooled" else block["cuts"][k]
            require(passed is (value >= cut), "threshold")
            if not passed:
                arms[k] = dict(action="review", reason="speaker_uncertain")
    require(arms[selected] == {k: current[k] for k in initial}, "changed action " + r.key)
    if current["action"] == "propose":
        require(current["v3"]["action"] == "propose" and not eligible, "promotion")
    return dict(**arms[selected], arms=arms, calls=current["calls"], tokens=current["tokens"])


def replay(agent, r, source, n, *, live=False):
    encode, embed = inputs(r, source, n)
    calls = []

    def capture(ids):
        calls.append(len(ids))
        return embed(ids)

    prior = one(agent.base, r, n, encode, embed)
    value = one(agent, r, n, encode, capture)
    require(
        len(calls) == value["calls"] <= 1 and sum(calls) == value["tokens"] <= 128, "hidden call"
    )
    if live:
        check_value(source)
        value["ms"] = source["ms"]
        if calls:
            value["vector"] = source["vector"]
        require(digest(value) == digest(source), "changed decision " + r.key)
    record = reconstruct(r, value, prior, agent.selected)
    if live:
        record["ms"] = value["ms"]
    return record


def regression(agent, name, path, lock, parts):
    doc = unpack(path)
    require(doc["plan"] == sha(lock), "previous inputs")
    old = doc["records"] if name == "sixth" else doc["live"]["customer"]
    lengths = read(lock)["lengths"]
    rows = [r for part in parts.values() for r in part]
    require(set(old) == set(lengths) == {r.key for r in rows}, "inventory")
    choices = {r.key: replay(agent, r, old[r.key], lengths[r.key]) for r in rows}
    affected = {
        r.key: choices[r.key] for r in rows if choices[r.key]["arms"]["seventh"]["action"] == "ask"
    }
    return dict(
        trial=sha(path),
        table=table(rows, choices, ARMS),
        prior_questions=affected,
        errors=[
            r.key for r in rows if not r.gold and choices[r.key]["action"] in ("ask", "propose")
        ],
    )


def gates(plan, cohorts, overall, ms):
    goal = plan["goals"]
    current = plan["selected"]
    base = overall["seventh"]
    chosen = overall[current]

    def third(mode):
        return sum(cohorts[k]["arms"][mode]["other_asks"] for k in ("relay", "retold"))

    return dict(
        kept_proposals=chosen["correct"] == base["correct"] > 0,
        retention=chosen["asked"] >= goal["retain"] * base["asked"] > 0,
        fewer_third_party=third(current) < third("seventh"),
        zero_third_party=third(current) == goal["stretch"],
        zero_wrong=chosen["wrong"] == goal["wrong"],
        withdrawal=chosen["withdraw_asks"] == goal["withdraw_asks"],
        no_extra_calls=chosen["calls"] == base["calls"],
        latency=ms["p95_ms"] < goal["p95_ms"],
    )


def summarize(data):
    plan = verified()
    parts = groups()
    records = data["records"]
    require(
        data["plan"] == sha(LOCK) and data["runs"] and set(records) == set(plan["lengths"]),
        "coverage",
    )
    for stats in data["runs"].values():
        runtime(stats)
    for item in data["interruptions"]:
        x = item["interrupted"]
        require(
            item["plan"] == data["plan"]
            and item["errors"]
            and x["calls"] == 1
            and x["tokens"] == plan["lengths"][item["key"]]
            and x["reason"] == "model_failure"
            and x["action"] == "review",
            "interruption",
        )
    agent = SpeakerAgent(Origin.CUSTOMER)
    channels = {e: SpeakerAgent(e) for e in Origin if e != Origin.CUSTOMER}
    require(plan["selected"] == agent.selected, "selected head")
    choices = {}
    all_rows = []
    for part in parts.values():
        for r in part:
            all_rows.append(r)
            n = plan["lengths"][r.key]
            choices[r.key] = replay(agent, r, records[r.key], n, live=True)
            for policy in channels.values():
                response = one(policy, r, n, unexpected, unexpected)
                require(
                    response
                    == dict(
                        action="review",
                        reason="unverified_channel",
                        calls=0,
                        tokens=0,
                        ms=response["ms"],
                    ),
                    "source",
                )
    cohorts = {k: profile(rows, choices, ARMS) for k, rows in parts.items()}
    overall = profile(all_rows, choices, ARMS)
    by_topic = {
        g: table([r for r in all_rows if r.group == g], choices, ARMS)
        for g in sorted({r.group for r in all_rows})
    }
    language_switch = [r for r in all_rows if int(r.group[2:]) > 20]
    changes = {
        k: [
            r.key
            for r in all_rows
            if r.gold == flag
            and choices[r.key]["arms"]["seventh"]["action"] == "ask"
            and choices[r.key]["action"] == "review"
        ]
        for k, flag in (("lost", True), ("avoided", False))
    }
    ms = latency([v["ms"] for v in records.values()])
    checks = gates(plan, cohorts, overall["arms"], ms)
    return dict(
        schema="llmguard.speaker.report.v1",
        trial=digest(data),
        plan=data["plan"],
        selected=agent.selected,
        checks=checks,
        passes=all(checks.values()),
        groups=cohorts,
        overall=overall,
        topics=by_topic,
        late_topics=profile(language_switch, choices, ARMS),
        changes=changes,
        interrupted=len(data["interruptions"]),
        non_direct_checks=len(channels) * len(records),
        reasons=dict(Counter(r["reason"] for r in records.values())),
        cases=choices,
        calls_ms=latency([r["ms"] for r in records.values() if r["calls"]]),
        regression=dict(
            sixth=regression(agent, "sixth", BASELINE, EARLIER, sixth()),
            seventh=regression(agent, "seventh", PREVIOUS_TRIAL, PREVIOUS, seventh()),
        ),
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    obj = summarize(unpack(trial))
    if write:
        save(report, obj)
    require(digest(obj) == digest(read(report)), "incorrect report")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    obj = verify(a.trial, a.report, write=a.save)
    print(obj["checks"], obj["overall"]["latency"])
    print(obj["overall"]["arms"])
    for key, group in obj["regression"].items():
        print(key, group["table"][obj["selected"]], group["errors"])
