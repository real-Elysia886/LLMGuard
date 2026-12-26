"""Run and replay the Agent-aware v3 handoff on the frozen CPU Q8 model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_agent import LOCK, AgentContext, route_request, v3_model, validate_decision
from scripts.refund_deploy import latency
from scripts.refund_eval import read, write
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_scenarios import SPLITS, scenarios

REPORT = Path("evidence/refund-agent-pilot.json")
SCHEMA = "llmguard.refund.agent-v3.report"


def items():
    return [row for split in SPLITS for row in scenarios(split)]


def totals(batch, traces):
    correct = sum(row.gold and traces[row.key]["keep"] for row in batch)
    wrong = sum(not row.gold and traces[row.key]["keep"] for row in batch)
    return {
        "n": len(batch),
        "positive": sum(row.gold for row in batch),
        "correct": correct,
        "missed": sum(row.gold and not traces[row.key]["keep"] for row in batch),
        "wrong": wrong,
        "calls": sum(traces[row.key]["calls"] for row in batch),
        "tokens": sum(traces[row.key]["tokens"] for row in batch),
        "paths": {
            name: sum(traces[row.key]["path"] == name for row in batch)
            for name in ("state", "host", "student", "manual", "q8", "too_long", "ambiguous")
            if any(traces[row.key]["path"] == name for row in batch)
        },
        "wrong_ids": [row.key for row in batch if not row.gold and traces[row.key]["keep"]],
        "latency": latency([traces[row.key]["ms"] for row in batch]),
        "reviewed": latency([traces[row.key]["ms"] for row in batch if traces[row.key]["calls"]]),
    }


def summarize(live):
    result = {"all": totals(items(), live)}
    for split in SPLITS:
        batch = scenarios(split)
        result[split] = {"all": totals(batch, live)}
        for lang in ("zh", "en"):
            result[split][lang] = totals([row for row in batch if row.lang == lang], live)
    baseline = read(Path("evidence/refund-trial.json"))["summary"]["results"]["combined"]["all"]
    overall = result["all"]
    result["comparison"] = {
        "baseline_correct": baseline["correct"],
        "correct_delta": overall["correct"] - baseline["correct"],
        "baseline_wrong": baseline["wrong"],
        "wrong_delta": overall["wrong"] - baseline["wrong"],
        "baseline_calls": baseline["calls"],
        "call_delta": overall["calls"] - baseline["calls"],
    }
    return result


def state_checks(lock):
    def no_model(_):
        raise AssertionError("state gate called inference")

    checks = {}
    for phase in ("awaiting_review", "approved_pending_commit", "closed", "withdrawn", "committed"):
        value = route_request(
            "SNZ001 请退我 15 元。",
            AgentContext(phase),
            lock,
            lambda _: [151643],
            no_model,
        )
        validate_decision(value)
        checks[phase] = value
    value = route_request(
        "SNZ001 请退我 15 元。",
        AgentContext("new", follow_up=True),
        lock,
        lambda _: [151643],
        no_model,
    )
    validate_decision(value)
    checks["new_follow_up"] = value
    return checks


def evaluate(cpu, base, server, path=LOCK, output=REPORT, raw_dir=None):
    if output.exists():
        raise FileExistsError("choose a new Agent v3 report path")
    lock = read(path)
    fit = read(cpu / "fit.json")
    head = fit["head"]
    live = {}
    raw = (raw_dir or output.parent) / ("raw-" + output.name)
    if raw.exists():
        raise FileExistsError("choose a new raw Agent v3 report path")
    with runtime(cpu, base, server, fit["build"]["gguf"]) as encoder:
        start = time.perf_counter_ns()

        def infer(ids):
            return predict(encoder.embed(ids), head)

        for row in items():
            started = time.perf_counter_ns()
            trace = route_request(
                row.message,
                AgentContext(),
                lock,
                encoder.tokens,
                infer,
            )
            trace["ms"] = round((time.perf_counter_ns() - started) / 1e6, 4)
            validate_decision(trace)
            live[row.key] = trace
        runtime_stats = dict(encoder.stats)
        runtime_stats["probe_wall_ms"] = round((time.perf_counter_ns() - start) / 1e6, 3)
    record = {
        "schema": SCHEMA,
        "lock": sha(path),
        "model": v3_model(lock["model"])["screen"],
        "runtime": runtime_stats,
        "state_checks": state_checks(lock),
        "live": live,
    }
    write(raw, record)
    record["summary"] = summarize(live)
    write(output, record)
    print(record["summary"]["all"], record["summary"]["comparison"])


def verify(path=LOCK, output=REPORT):
    record = read(output)
    lock = read(path)
    if record["schema"] != SCHEMA or record["lock"] != sha(path):
        raise ValueError("wrong Agent v3 lock")
    if record["model"] != v3_model(lock["model"])["screen"]:
        raise ValueError("Agent v3 screen changed")
    data = {row.key: row for row in items()}
    if set(record["live"]) != set(data):
        raise ValueError("missing Agent v3 decision")
    for key, trace in record["live"].items():
        row = data[key]

        def tokenize(text, item=row):
            if text != item.text:
                raise ValueError("masked input changed")
            return range(lock["lengths"][item.key])

        expected = route_request(
            row.message,
            AgentContext(),
            lock,
            tokenize,
            lambda _, saved=trace: saved.get("teacher"),
        )
        if trace != dict(expected, ms=trace["ms"]):
            raise ValueError(f"Agent v3 decision changed {key}")
        validate_decision(trace)
    if record["state_checks"] != state_checks(lock):
        raise ValueError("state contract changed")
    summary = summarize(record["live"])
    if summary != record["summary"]:
        raise ValueError("Agent v3 summary changed")
    if summary["all"]["wrong"] != 0 or summary["comparison"]["correct_delta"] <= 0:
        raise ValueError("Agent v3 gate failed")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("evaluate", "verify"), nargs="?", default="verify")
    arguments(parser)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "evaluate":
        evaluate(args.cpu, args.base, args.server, args.lock, args.output, args.raw_dir)
    print("Verified Agent v3", verify(args.lock, args.output)["comparison"])
