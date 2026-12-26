"""Replay every readout from saved embeddings and audit the host's routing decisions."""

from __future__ import annotations

import argparse
import base64
import gzip
import math
from collections import Counter
from pathlib import Path

from llmguard.serde import parse
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_agent import AgentContext
from scripts.refund_deploy import FROZEN, latency
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, VARIANTS
from scripts.refund_shift_eval import one, require, totals
from scripts.refund_shift_fit import PACK
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer import ARMS, Readouts, TransferAgent
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import OLD_TRIAL, PLAN, TRIAL, verify_plan
from scripts.refund_transfer_testset import LABELS, groups

REPORT = DATA / "refund-transfer-report.json"


def unpack(path, limit=64 * 1024**2):
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, "oversized evidence")
    return parse(raw.decode("utf8"))


def runtime(stats):
    ref = read(FROZEN)["runtime"]
    require(
        stats["threads"] == 2
        and stats["minimum_available_mib"] >= 1024
        and stats["ready_ms"] > 0
        and all(stats[k] == ref[k] for k in ("tokenizers", "server")),
        "wrong runtime",
    )


def replay(agent, reader, row, record, n, arms_to_check=ARMS):
    p = candidate(row.message).proposal
    if (
        p
        and p.tool == "refund"
        and (p.order_id != row.order or p.amount_cents != row.cents or p.amount_cents > 10000)
    ):

        def unexpected(_):
            raise AssertionError("intake called the model")

        result = one(agent, row, n, unexpected, unexpected)
        require(
            0 < record["ms"] < math.inf
            and result["action"] == "discard"
            and digest(dict(result, ms=record["ms"])) == digest(record),
            "intake discard",
        )
        return

    def tokenize(text):
        require(text == row.text, "different masked input")
        return [0] * n if n <= 128 else []

    plan, ids = agent.plan(row.message, tokenize)
    score = None
    vector = {}
    if plan["need"]:
        require(1 <= len(ids) <= 128 and "vector" in record, "missing or long input")
        buf = base64.b64decode(record["vector"], validate=True)
        require(len(buf) == PACK.size, "vector dimension")
        score = reader(PACK.unpack(buf))
        vector["vector"] = record["vector"]
    arms = agent.results(plan, score)
    base = agent.router.route(row.message, AgentContext(), tokenize, lambda _: score["binary"])
    require(arms["v3"]["action"] == base["advice"], "baseline drift " + row.key)
    require(
        all(base["keep"] or arms[arm]["action"] != "propose" for arm in arms_to_check),
        "promotion " + row.key,
    )
    ms = record["ms"]
    require(type(ms) in (int, float) and 0 < ms < math.inf, "time")
    expected = dict(
        **arms["guarded"],
        score=score,
        plan=plan,
        arms=arms,
        calls=int(plan["need"]),
        tokens=len(ids) if plan["need"] else 0,
        ms=ms,
        **vector,
    )
    require(digest(expected) == digest(record), "record " + row.key)


def validate(data, plan, cohorts):
    require(data["plan"] == sha(PLAN) and data["runs"], "trial provenance")
    for stats in data["runs"].values():
        runtime(stats)
    records = data["records"]
    require(set(records) == set(plan["lengths"]), "coverage")
    for item in data["interruptions"]:
        record = item["interrupted"]
        require(
            item["key"] in records
            and item["plan"] == data["plan"]
            and record["action"] == "review"
            and record["reason"] == "model_failure"
            and record["calls"] == 1
            and record["tokens"] == records[item["key"]]["tokens"],
            "interruption",
        )
    agent = TransferAgent()
    reader = Readouts(read(BINARY)["head"])
    old = unpack(OLD_TRIAL)["records"]
    deltas = []
    drift = []
    for part in cohorts.values():
        for row in part:
            r = records[row.key]
            replay(agent, reader, row, r, plan["lengths"][row.key])
            if row.key in old:
                prior = old[row.key]
                if (
                    r["arms"]["previous"] != prior["arms"]["guarded"]
                    or r["calls"] != prior["calls"]
                ):
                    drift.append(row.key)
                if prior["score"]:
                    for head, n in (("local", 3), ("open", 4)):
                        deltas.extend(
                            abs(r["score"][head][j] - prior["score"][head][j]) for j in range(n)
                        )
                    deltas.append(abs(r["score"]["binary"] - prior["score"]["binary"]))
    require(set(old) <= set(records), "incomplete regression")
    return dict(n=len(old), changed=drift, max_score_delta=max(deltas))


def opportunities(stats):
    return stats["correct"] + stats["asked"]


def comparable(record, arms=ARMS):
    """A host discard precedes all five arms. Never assign it a classifier score."""
    if "arms" in record:
        return record
    require(record["action"] == "discard" and record["calls"] == 0, "intake")
    return dict(
        record,
        plan=dict(path="intake", need=False),
        arms={k: dict(action="discard", reason=record["reason"]) for k in arms},
    )


def breakdown(rows, records, arms=ARMS):
    def table(part):
        n = sum(records[r.key]["action"] == "discard" for r in part)
        result = {arm: dict(totals(part, records, arm), discard=n) for arm in arms}
        if "no_topic" in arms:
            base_calls = sum(records[r.key]["plan"].get("eligible", False) for r in part)
            for arm in ("previous", "transfer", "no_topic"):
                result[arm]["calls"] = base_calls
        for item in result.values():
            require(
                sum(
                    item[k]
                    for k in (
                        "correct",
                        "wrong",
                        "asked",
                        "other_asks",
                        "review",
                        "stop",
                        "discard",
                    )
                )
                == len(part),
                "missing disposition",
            )
        return result

    def slice_by(keys, fn):
        return {k: table([r for r in rows if fn(r) == k]) for k in keys}

    def wrong(arm, actions):
        return [
            r.key for r in rows if not r.gold and records[r.key]["arms"][arm]["action"] in actions
        ]

    def covered(arm):
        return {
            r.key
            for r in rows
            if r.gold and records[r.key]["arms"][arm]["action"] in ("ask", "propose")
        }

    def top(arm):
        return [r.key for r in rows if r.gold and records[r.key]["arms"][arm]["action"] == "stop"]

    encoded = [r for r in rows if records[r.key]["calls"]]

    def times(part):
        return latency([records[r.key]["ms"] for r in part])

    by = table(rows)
    result = dict(
        arms=by,
        latency=times(rows),
        encoded=times(encoded),
        tokens=sum(records[r.key]["tokens"] for r in rows),
        wrong={arm: wrong(arm, ("propose",)) for arm in arms},
        wrong_asks={arm: wrong(arm, ("ask",)) for arm in arms},
        stopped_positives={arm: top(arm) for arm in arms},
        reasons=dict(Counter(records[r.key]["reason"] for r in rows)),
        changes={
            arm: dict(
                gained=sorted(covered("guarded") - covered(arm)),
                lost=sorted(covered(arm) - covered("guarded")),
            )
            for arm in arms[:-1]
        },
    )
    if len({r.lang for r in rows}) > 1:
        result["languages"] = slice_by(("zh", "en"), lambda r: r.lang)
    if rows[0].group.startswith(("FT", "NS", "MT")):
        result["topics"] = slice_by(sorted({r.group for r in rows}), lambda r: r.group)
        result["variants"] = slice_by(VARIANTS, lambda r: VARIANTS[int(r.key[-1])])
        if rows[0].group.startswith("FT"):
            result["code_switch"] = table([r for r in rows if int(r.group[2:]) > 20])
        if rows[0].group.startswith("MT"):
            result["code_switch"] = table([r for r in rows if int(r.group[2:]) > 16])
    if rows[0].group in LABELS:
        result["intents"] = slice_by(LABELS, lambda r: r.group)
    return result


def summarize(data):
    plan = verify_plan()
    cohorts = groups()
    stability = validate(data, plan, cohorts)
    records = {k: comparable(v) for k, v in data["records"].items()}
    report = {k: breakdown(part, records) for k, part in cohorts.items()}
    targets = plan["targets"]
    new = {name: report[name]["arms"]["guarded"] for name in cohorts}

    def improved(k):
        return opportunities(new[k]) > opportunities(report[k]["arms"]["previous"])

    checks = {k + "_gain": improved(k) for k in targets["positive_opportunities"]}
    checks.update(
        retained=new[targets["retained"]]["correct"] > 0,
        no_false_proposals=all(x["wrong"] == targets["wrong"] for x in new.values()),
        no_withdrawal_questions=all(
            x["withdraw_asks"] == targets["withdraw_asks"] for x in new.values()
        ),
        regression_questions=all(
            new[k]["other_asks"] == targets["previous_other_asks"]
            for k in ("mixed", "regression", "novel", "raw")
        ),
        same_baseline=not stability["changed"],
        latency=report["fresh"]["latency"]["p95_ms"] < targets["p95_ms"],
        budget=all(
            0 <= r["calls"] <= targets["max_calls"] and r["tokens"] <= targets["max_tokens"]
            for r in records.values()
        ),
    )
    return dict(
        schema="llmguard.transfer.report.v1",
        plan=data["plan"],
        trial=digest(data),
        total=len(records),
        calls=sum(r["calls"] for r in records.values()),
        runs=data["runs"],
        failures=len(data["interruptions"]),
        stability=stability,
        groups=report,
        checks=checks,
        passes=all(checks.values()),
    )


def verify(trial=TRIAL, report=REPORT):
    data = unpack(trial)
    actual = summarize(data)
    require(digest(actual) == digest(read(report)), "transfer report")
    return data, actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    if args.save:
        report = summarize(unpack(args.trial))
        save(args.report, report)
    else:
        _, report = verify(args.trial, args.report)
    print(report["checks"], report["stability"])
    for name, item in report["groups"].items():
        print(name, item["arms"]["guarded"], item["latency"])


if __name__ == "__main__":
    main()
