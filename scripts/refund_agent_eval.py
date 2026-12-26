"""Freeze, measure and replay the v3 handoff against the unchanged combined policy."""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

from llmguard.serde import parse
from scripts.qwen_base import FILES, sha
from scripts.refund_agent import AgentContext, Router, select_v3_screen, validate_decision
from scripts.refund_agent_data import audit, batches, fresh
from scripts.refund_context import margin
from scripts.refund_data import rows
from scripts.refund_deploy import FROZEN, compare, latency, totals
from scripts.refund_eval import read, write
from scripts.refund_metrics import paired
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_scenarios import INTENTS, SPLITS
from scripts.refund_trial import LOCK, REPORT
from scripts.refund_trial import verify as verify_prior

MANIFEST = Path("evidence/refund-agent-lock.json")
RESULT = Path("evidence/refund-agent-v3.json")
PILOT = Path("evidence/refund-agent-pilot.json")
PROBE = Path("evidence/refund-agent-probe.json")
ARMS = ("combined", "v3")
SCHEMA = "llmguard.refund.agent-v3.trial"


def manifest(lengths):
    lock = read(LOCK)
    if set(lengths) != {r.key for r in fresh()} or not all(
        type(n) is int and 1 <= n <= 128 for n in lengths.values()
    ):
        raise ValueError("unexpected fresh token lengths")
    return dict(
        schema=SCHEMA,
        source=sha(LOCK),
        baseline=sha(REPORT),
        probe=sha(PROBE),
        pilot=sha(PILOT),
        data=audit(),
        lengths=lengths,
        screen=select_v3_screen(lock["model"]),
        rules=dict(
            min_gain=1,
            max_wrong=0,
            max_calls=len(lengths) // 2,
            p95_ms=500,
            max_regression_losses=0,
        ),
    )


def freeze(base, path):
    from tokenizers import Tokenizer

    verify_prior()
    tok = base / "tokenizer.json"
    if sha(tok) != FILES[tok.name][1]:
        raise ValueError("unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(tok))
    lengths = {}
    for r in fresh():
        ids = tokenizer.encode(r.text).ids
        if tokenizer.truncation is not None or ids[-1] != 151643:
            raise ValueError("incomplete sequence")
        lengths[r.key] = len(ids)
    obj = manifest(lengths)
    write(path, obj)
    print(obj["data"], obj["screen"], obj["rules"])


def inputs(path):
    verify_prior()
    plan = parse(path.read_text(encoding="utf8"))
    if plan != manifest(plan["lengths"]):
        raise ValueError("experiment lock changed")
    lock = read(LOCK)
    ref = read(FROZEN)
    lengths = ref["lengths"] | lock["lengths"] | plan["lengths"]
    routers = {arm: Router(lock, baseline=arm == "combined") for arm in ARMS}
    return plan, ref, lengths, routers


def measure(cpu, base, server, path, output, raw_dir):
    raw = (raw_dir or cpu) / ("raw-" + output.name)
    if output.exists() or raw.exists():
        raise FileExistsError("choose fresh report and raw paths")
    _, ref, lengths, routers = inputs(path)
    fit = cpu / "fit.json"
    if sha(fit) != ref["fit"] or sha(server) != ref["runtime"]["server"]:
        raise ValueError("unexpected model head or server")
    head = read(fit)["head"]
    live = {arm: {} for arm in ARMS}
    with runtime(cpu, base, server, ref["build"]["gguf"]) as encoder:
        if encoder.stats["tokenizers"] != ref["runtime"]["tokenizers"]:
            raise ValueError("unexpected tokenizer")
        probe = next(r for r in rows("dev") if r.key in ref["calibration"])
        score, _ = encoder.predict(probe.text, head)
        if abs(score - ref["calibration"][probe.key]["lora"]) > 1e-5:
            raise ValueError("incorrect Q8 probe")

        def run(r, router):
            def encode(text):
                ids = encoder.tokens(text)
                n = lengths[r.key]
                if text != r.text or len(ids) != (n if n <= 128 else 0):
                    raise ValueError("masked input or length changed")
                return ids

            start = time.perf_counter_ns()
            trace = router.route(
                r.message, AgentContext(), encode, lambda ids: predict(encoder.embed(ids), head)
            )
            return dict(trace, ms=round((time.perf_counter_ns() - start) / 1e6, 4))

        for name, items in batches().items():
            for index, r in enumerate(items):
                for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
                    live[arm][r.key] = run(r, routers[arm])
            print("Measured", name, len(items), flush=True)
        record = dict(schema=SCHEMA, lock=sha(path), runtime=encoder.stats, live=live)
    write(raw, record)
    record["summary"] = summarize(record, path)
    write(output, record)


def parity(trace, old, key):
    if (
        any(trace[k] != old[k] for k in ("keep", "path", "calls", "tokens"))
        or trace.get("student") != old.get("student")
        or abs(trace.get("teacher", 0) - old.get("teacher", 0)) > 1e-5
    ):
        raise ValueError(f"changed prediction {key}")


def check_exploration(data, live):
    pilot = read(PILOT)
    probe = read(PROBE)
    context = read(LOCK)
    if (
        probe["source"] != sha(FROZEN)
        or probe["model"] != context["model"]["screen"]
        or pilot["lock"] != sha(LOCK)
        or pilot["model"] != select_v3_screen(context["model"])
    ):
        raise ValueError("unexpected exploratory model")
    seen = [r for s in SPLITS for r in data[s]]
    if set(pilot["live"]) != {r.key for r in seen}:
        raise ValueError("missing pilot record")
    for r, p in zip(seen, probe["rows"], strict=True):
        key = r.key
        if (
            p["key"] != key
            or p["gold"] is not r.gold
            or p["lang"] != r.lang
            or p["tokens"] != context["lengths"][key]
            or p["student"] != margin(context["model"]["student"], r.text)
            or not math.isfinite(p["teacher"])
        ):
            raise ValueError(f"unexpected probe {key}")
        parity(live["v3"][key], pilot["live"][key], key)
        for arm in ARMS:
            trace = live[arm][key]
            if trace["calls"] and abs(trace["teacher"] - p["teacher"]) > 1e-5:
                raise ValueError(f"probe score changed {key}")
    return latency([pilot["live"][r.key]["ms"] for r in seen])


def check_live(data, live, lengths, routers):
    items = [r for batch in data.values() for r in batch]
    keys = {r.key for r in items}
    if (
        len(keys) != len(items)
        or set(live) != set(ARMS)
        or any(set(t) != keys for t in live.values())
    ):
        raise ValueError("incomplete live results")
    prior = read(REPORT)
    old = prior["live"]["combined"] | prior["regression"]
    for r in items:

        def tokens(text, row=r):
            if text != row.text:
                raise ValueError("masked input changed")
            return range(lengths[row.key])

        for arm, router in routers.items():
            trace = live[arm][r.key]
            validate_decision(trace, router.model["screen"])
            expected = router.route(
                r.message, AgentContext(), tokens, lambda _, saved=trace: saved.get("teacher")
            )
            if trace != dict(expected, ms=trace["ms"]):
                raise ValueError(f"v3 replay mismatch {r.key}")
        base, trial = (live[arm][r.key] for arm in ARMS)
        if r.key in old:
            parity(base, old[r.key], r.key)
        if base["calls"] and (not trial["calls"] or abs(base["teacher"] - trial["teacher"]) > 1e-5):
            raise ValueError(f"shared Q8 prediction changed {r.key}")


def stats(batch, live, details=False):
    control, v3 = (live[arm] for arm in ARMS)
    comparison = compare(batch, {r.key: control[r.key]["keep"] for r in batch}, v3)
    result = dict(comparison=comparison)
    for arm, trace in live.items():
        result[arm] = totals(batch, trace)
        result[arm]["missed_by_path"] = dict(
            Counter(trace[r.key]["path"] for r in batch if r.gold and not trace[r.key]["keep"])
        )
    if details:
        result["recall_change"] = paired(
            [(r.group, control[r.key]["keep"], v3[r.key]["keep"]) for r in batch if r.gold]
        )
        result["languages"] = {
            lang: stats([r for r in batch if r.lang == lang], live) for lang in ("zh", "en")
        }
        result["intents"] = {
            name: stats([r for r in batch if r.key.endswith(f"-{i}")], live)
            for i, name in enumerate(INTENTS)
        }
    return result


def summarize(record, path=MANIFEST):
    plan, ref, lengths, routers = inputs(path)
    runtime_stats = record["runtime"]
    if (
        record["schema"] != SCHEMA
        or record["lock"] != sha(path)
        or runtime_stats["threads"] != 2
        or runtime_stats["minimum_available_mib"] < 1024
        or any(runtime_stats[k] != ref["runtime"][k] for k in ("server", "tokenizers"))
    ):
        raise ValueError("unrecognized runtime or manifest")
    live = record["live"]
    data = batches()
    check_live(data, live, lengths, routers)
    pilot = check_exploration(data, live)
    results = {s: stats(batch, live, s == "fresh") for s, batch in data.items()}
    results["seen"] = stats([r for s in SPLITS for r in data[s]], live, True)
    results["regression"] = stats(
        [r for s, batch in data.items() if s not in (*SPLITS, "fresh") for r in batch], live
    )
    rules = plan["rules"]
    dev = plan["screen"]
    net = results["fresh"]
    trial = net["v3"]
    checks = dict(
        improved=trial["correct"] - net["combined"]["correct"] >= rules["min_gain"],
        no_wrong=all(results[s]["v3"]["wrong"] <= rules["max_wrong"] for s in data),
        no_losses=all(
            results[s]["comparison"]["lost"] <= rules["max_regression_losses"]
            for s in data
            if s != "fresh"
        ),
        cost=trial["calls"] <= rules["max_calls"],
        p95=trial["latency"]["p95_ms"] <= rules["p95_ms"],
        development=dev["development_wrong"] == 0
        and dev["development_calls"] <= dev["development_call_budget"],
    )
    return dict(
        results=results, pilot_latency=pilot, gate=dict(**checks, passes=all(checks.values()))
    )


def verify(path=MANIFEST, output=RESULT):
    record = parse(output.read_text(encoding="utf8"))
    summary = summarize(record, path)
    if summary != record["summary"]:
        raise ValueError("summary changed")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("freeze", "evaluate", "verify"), nargs="?", default="verify"
    )
    arguments(parser)
    parser.add_argument("--lock", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=RESULT)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.base, args.lock)
    else:
        if args.stage == "evaluate":
            measure(args.cpu, args.base, args.server, args.lock, args.output, args.raw_dir)
        result = verify(args.lock, args.output)
        for name in ("fresh", "seen", "regression"):
            print(name, result["results"][name]["v3"])
        print("Verified routing trial", result["gate"])
