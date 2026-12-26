"""Verify controls, exact readouts and decisions. Keep any failed goals in the report."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_cooperation_check import inputs, profile, table
from scripts.refund_cooperation_eval import one
from scripts.refund_deploy import latency
from scripts.refund_dialogue import ARMS, DialogueAgent
from scripts.refund_dialogue_data import (
    EXTERNAL,
    GROUPS,
    LOCK,
    REPORT,
    TRIAL,
    VARIANTS,
    groups,
    verified,
)
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save


def replay(ag, r, record, n):
    calls = []
    tokenize, embed = inputs(r, record, n)

    def measure_once(ids):
        calls.append(len(ids))
        return embed(ids)

    value = one(ag, r, n, tokenize, measure_once)
    require(
        len(calls) == record["calls"] <= 1 and sum(calls) == record["tokens"],
        "actual calls " + r.key,
    )
    latency([record["ms"]])
    value["ms"] = record["ms"]
    if calls:
        require(
            r.text.count("[id]") == r.text.count("[sum]") == 1
            and not any(c.isdigit() for c in r.text)
            and len(r.text) <= 360,
            "unmasked",
        )
        value["vector"] = record["vector"]
    require(digest(value) == digest(record), "changed decision " + r.key)
    if "arms" not in record:
        require(
            value["action"] == "discard"
            and value["reason"] in ("scope", "amount", "balance")
            and not calls,
            "early stop",
        )
        return
    old = one(ag.previous, r, n, tokenize, embed)
    rev = one(ag.previous.history, r, n, tokenize, embed)
    require(
        old["calls"] == value["calls"]
        and rev["calls"] == value["history_calls"]
        and old["score"] == value["score"]
        and old["support"] == value["support"]
        and all(
            value["arms"][tag] == {k: x[k] for k in ("action", "reason")}
            for tag, x in (("fifth", old), ("history", rev))
        ),
        "comparison drift " + r.key,
    )
    for tag, arm in value["arms"].items():
        if arm["action"] == "propose":
            require(
                value["v3"]["action"] == old["action"] == rev["action"] == "propose", "new proposal"
            )
        if tag != "history" and arm["action"] == "ask":
            require(old["action"] in ("ask", "review"), "bypass")


def validate(doc, plan, parts):
    require(doc["plan"] == sha(LOCK) and doc["runs"], "source")
    for stats in doc["runs"].values():
        runtime(stats)
    lengths = plan["lengths"]
    records = doc["records"]
    require(set(records) == set(lengths), "missing records")
    for item in doc["interruptions"]:
        z = item["interrupted"]
        require(
            item["plan"] == doc["plan"]
            and item["errors"]
            and z["calls"] == 1
            and z["reason"] == "model_failure"
            and z["action"] == "review"
            and z["tokens"] == lengths[item["key"]],
            "interruption",
        )
    ag = DialogueAgent()
    require(ag.selected == plan["selected"], "selection")
    for name, part in parts.items():
        for r in part:
            rec = records[r.key]
            replay(ag, r, rec, lengths[r.key])
            if r.key in plan["groups"][name]["ambiguous"]:
                require(
                    rec["calls"] == 0 and rec["action"] == "stop" and rec["reason"] == "ambiguous",
                    "ambiguous price " + r.key,
                )


def checks(plan, stats, timing, records):
    selected = plan["selected"]
    goals = plan["goals"]

    def get(k, arm=selected):
        return stats[k]["arms"][arm]

    zh = stats["request"]["languages"]["zh"]
    return dict(
        more=get("request")["asked"] > get("request", "fifth")["asked"],
        more_zh=zh[selected]["asked"] > zh["fifth"]["asked"],
        retained=get("direct")["correct"] >= get("direct", "fifth")["correct"] > 0,
        zero_false_proposals=all(get(k)["wrong"] == goals["wrong"] for k in stats),
        no_withdraw_questions=get("withdraw")["withdraw_asks"] == goals["withdraw_asks"],
        history=get("history")["other_asks"] <= get("history", "fifth")["other_asks"],
        other=get("other")["other_asks"] <= get("other", "fifth")["other_asks"],
        external=all(get(k)["other_asks"] <= get(k, "fifth")["other_asks"] for k in VARIANTS),
        budget=all(
            v["calls"] <= goals["max_calls"] and v["tokens"] <= goals["max_tokens"]
            for v in records.values()
        ),
        latency=timing["p95_ms"] < goals["p95_ms"],
    )


def delta(rows, records, ref, arm):
    def asked(r, choice):
        return records[r.key].get("arms", {}).get(choice, {}).get("action") == "ask"

    gains = [r.key for r in rows if asked(r, arm) and not asked(r, ref)]
    losses = [r.key for r in rows if not asked(r, arm) and asked(r, ref)]
    # Pairwise exact sign test, conditional on discordant messages. Descriptive only:
    # translations share topics and hand-authored templates.
    import math

    n = len(gains) + len(losses)
    tail = sum(math.comb(n, j) for j in range(min(len(gains), len(losses)) + 1))
    return dict(gains=gains, losses=losses, nominal_p=min(1, 2 * tail / (2**n)))


def summarize(data):
    plan = verified()
    parts = groups()
    validate(data, plan, parts)
    records = data["records"]
    selected = plan["selected"]
    stats = {name: profile(rows, records, ARMS) for name, rows in parts.items()}
    authored = [r for k in GROUPS for r in parts[k]]
    mixed = [r for r in authored if int(r.group[2:]) > 24]
    timing = latency([records[r.key]["ms"] for r in authored])
    checks_run = checks(plan, stats, timing, records)
    external = read(EXTERNAL)
    cases = parts["request"]
    topic = {
        key: table([r for r in authored if r.group == key], records, ARMS)
        for key in sorted({r.group for r in authored})
    }
    paired = {tag: delta(cases, records, tag, selected) for tag in ARMS if tag != selected}
    # Count semantic groups (both languages), not independent translations.
    by_topic = {
        k: sum(
            int(records[r.key]["arms"][selected]["action"] == "ask")
            - int(records[r.key]["arms"]["fifth"]["action"] == "ask")
            for r in cases
            if r.group == k
        )
        for k in topic
    }
    return dict(
        schema="llmguard.dialogue.report.v1",
        trial=digest(data),
        plan=data["plan"],
        n=len(records),
        calls=sum(r["calls"] for r in records.values()),
        selected=selected,
        groups=stats,
        authored=table(authored, records, ARMS),
        code_switch=profile(mixed, records, ARMS),
        latency=timing,
        topics=topic,
        paired=paired,
        topic_changes=dict(Counter(str(x) for x in by_topic.values())),
        reasons={
            k: dict(Counter(records[r.key]["reason"] for r in rows)) for k, rows in parts.items()
        },
        external=dict(
            pairs=len(external["rows"]),
            intents=len(external["counts"]),
            scenarios=len({r["scenario"] for r in external["rows"]}),
            by_intent={
                g: {
                    k: table([r for r in parts[k] if r.group == g], records, ARMS)[selected]
                    for k in VARIANTS
                }
                for g in sorted(external["counts"])
            },
        ),
        failures=len(data["interruptions"]),
        checks=checks_run,
        passes=all(checks_run.values()),
    )


def verify(trial=TRIAL, report=REPORT, *, write=False):
    result = summarize(unpack(trial))
    if write:
        save(report, result)
    require(digest(result) == digest(read(report)), "report drift")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    report = verify(a.trial, a.report, write=a.save)
    print(report["checks"], report["n"], report["calls"], report["latency"])
    for k, part in report["groups"].items():
        print(k, part["arms"][report["selected"]])
