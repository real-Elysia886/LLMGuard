"""CPU ablation with recorded, independently replayable predictions on five live paths."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_context import MODES, NEW, calibration, route
from scripts.refund_data import rows
from scripts.refund_deploy import FROZEN, RESULT, compare, groups, totals
from scripts.refund_deploy import audit as prior_audit
from scripts.refund_eval import read, write
from scripts.refund_gguf import check_memory
from scripts.refund_metrics import paired
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_scenarios import INTENTS, SPLITS, audit, scenarios

LOCK = Path("evidence/refund-context-lock.json")
REPORT = Path("evidence/refund-trial.json")


def freeze(source, base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    if sha(path) != FILES[path.name][1]:
        raise ValueError("unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.truncation is not None:
        raise ValueError("unexpected truncation")
    lengths = {}
    for split in SPLITS:
        for r in scenarios(split):
            ids = tokenizer.encode(r.text).ids
            if ids[-1] != 151643 or not 1 <= len(ids) <= 128:
                raise ValueError(f"unexpected length {r.key}")
            lengths[r.key] = len(ids)
    lock = dict(
        schema="llmguard.context.v1",
        model=read(source),
        lengths=lengths,
        source=sha(FROZEN),
        regression=sha(RESULT),
        data=audit(),
    )
    validate(lock)
    return lock


def validate(lock):
    if (
        lock["schema"] != "llmguard.context.v1"
        or lock["source"] != sha(FROZEN)
        or lock["regression"] != sha(RESULT)
        or lock["data"] != audit()
    ):
        raise ValueError("source or scenarios changed")
    ref = read(FROZEN)
    model = lock["model"]
    if model["train_sha256"] != ref["train_sha256"] or calibration(model["student"], ref) != (
        model["screen"],
        model["calibration"],
    ):
        raise ValueError("incorrect student or screen")
    if set(lock["lengths"]) != {r.key for s in SPLITS for r in scenarios(s)} or not all(
        type(n) is int and 1 <= n <= 128 for n in lock["lengths"].values()
    ):
        raise ValueError("missing or invalid lengths")
    return ref


def replay(items, mode, trace, ref, lock):
    if set(trace) != {r.key for r in items}:
        raise ValueError("missing or extra decisions")
    lengths = ref["lengths"] | lock["lengths"]
    for r in items:
        row = trace[r.key]

        def tokens(text, item=r):
            if text != item.text:
                raise ValueError("masked input changed")
            return range(lengths[item.key])

        expected = route(
            r.message,
            mode,
            ref,
            lock["model"],
            tokens,
            lambda _, result=row: result.get("teacher"),
        )
        if (
            row != dict(expected, ms=row["ms"])
            or type(row["keep"]) is not bool
            or type(row["calls"]) is not int
            or type(row["tokens"]) is not int
        ):
            raise ValueError(f"decision changed {r.key}")


def summarize(lock, live, regression):
    ref = validate(lock)
    if set(live) != set(MODES):
        raise ValueError("unexpected policy")
    new = {s: scenarios(s) for s in SPLITS}
    items = [r for batch in new.values() for r in batch]
    results = {}
    for mode, trace in live.items():
        replay(items, mode, trace, ref, lock)
        for r in items:
            if mode in ("student", "combined"):
                other = live["combined"][r.key]
            else:
                other = live["q8"][r.key]
            row = trace[r.key]
            if row["calls"] and not other["calls"]:
                raise ValueError("access pattern mismatch")
            if row["calls"] and abs(row["teacher"] - other["teacher"]) > 1e-5:
                raise ValueError("Q8 scores disagree")
        stats = {"all": totals(items, trace)}
        for split, batch in new.items():
            info = {"all": totals(batch, trace)}
            for lang in ("zh", "en"):
                info[lang] = totals([r for r in batch if r.lang == lang], trace)
            for j, intent in enumerate(INTENTS):
                info[intent] = totals([r for r in batch if r.key.endswith(f"-{j}")], trace)
            ref_actions = {r.key: live["cautious"][r.key]["keep"] for r in batch}
            info["vs_cautious"] = compare(batch, ref_actions, trace)
            if mode == "combined":
                info["recall_change"] = paired(
                    [(r.group, ref_actions[r.key], trace[r.key]["keep"]) for r in batch if r.gold]
                )
            stats[split] = info
        results[mode] = stats
    old = read(RESULT)["live"]["cautious"]
    previous = groups()
    replay([r for batch in previous.values() for r in batch], "combined", regression, ref, lock)
    checks = {}
    for split, batch in previous.items():
        original = {r.key: old[r.key]["keep"] for r in batch}
        checks[split] = {
            "all": totals(batch, regression),
            "vs_cautious": compare(batch, original, regression),
        }
    trial = results["combined"]
    delta = trial["context"]["recall_change"]["delta"]
    gate = dict(
        improved=delta >= 0.05,
        no_wrong=trial["all"]["wrong"] == 0,
        calls=trial["all"]["calls"] <= results["q8"]["all"]["calls"],
        p95=all(trial[s]["all"]["latency"]["p95_ms"] <= 500 for s in SPLITS),
    )
    return dict(results=results, regression=checks, gate=dict(**gate, passes=all(gate.values())))


def verify(path=LOCK, output=REPORT):
    prior_audit()
    record = read(output)
    stats = record["runtime"]
    if (
        record["lock"] != sha(path)
        or stats["threads"] != 2
        or stats["minimum_available_mib"] < 1024
        or stats["server"] != read(FROZEN)["runtime"]["server"]
    ):
        raise ValueError("unexpected run")
    result = summarize(read(path), record["live"], record["regression"])
    if result != record["summary"]:
        raise ValueError("trial summary mismatch")
    return result


def evaluate(cpu, base, server, path, output, raw_dir=None):
    raw = (raw_dir or cpu) / ("raw-" + output.name)
    if output.exists() or raw.exists():
        raise FileExistsError("choose a new output")
    lock = read(path)
    ref = validate(lock)
    if sha(cpu / "fit.json") != ref["fit"] or sha(server) != ref["runtime"]["server"]:
        raise ValueError("unexpected model or server")
    head = read(cpu / "fit.json")["head"]
    live = {m: {} for m in MODES}
    regression = {}
    with runtime(cpu, base, server, ref["build"]["gguf"]) as encoder:
        if encoder.stats["tokenizers"] != ref["runtime"]["tokenizers"]:
            raise ValueError("unexpected tokenizer")
        probe = next(r for r in rows("dev") if r.key in ref["calibration"])
        value, _ = encoder.predict(probe.text, head)
        if abs(value - ref["calibration"][probe.key]["lora"]) > 1e-5:
            raise ValueError("probe mismatch")

        def run(row, mode):
            check_memory()
            start = time.perf_counter_ns()
            out = route(
                row.message,
                mode,
                ref,
                lock["model"],
                encoder.tokens,
                lambda ids: predict(encoder.embed(ids), head),
            )
            return dict(out, ms=round((time.perf_counter_ns() - start) / 1e6, 4))

        for split in SPLITS:
            for i, r in enumerate(scenarios(split)):
                j = i % len(MODES)
                for mode in MODES[j:] + MODES[:j]:
                    live[mode][r.key] = run(r, mode)
                if (i + 1) % 64 == 0:
                    print(split, i + 1, encoder.stats["minimum_available_mib"], flush=True)
        for split, batch in groups().items():
            for r in batch:
                regression[r.key] = run(r, "combined")
            print("Regression", split, flush=True)
        record = dict(lock=sha(path), runtime=encoder.stats, live=live, regression=regression)
    write(raw, record)
    record["summary"] = summarize(lock, live, regression)
    write(output, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", default="verify", choices=["freeze", "evaluate", "verify"])
    arguments(p)
    p.add_argument("--model", default=NEW, type=Path)
    p.add_argument("--lock", default=LOCK, type=Path)
    p.add_argument("--output", default=REPORT, type=Path)
    p.add_argument("--raw-dir", type=Path)
    args = p.parse_args()
    if args.stage == "freeze":
        obj = freeze(args.model, args.base)
        write(args.lock, obj)
        print("Locked", obj["data"], obj["model"]["screen"])
    else:
        if args.stage == "evaluate":
            evaluate(args.cpu, args.base, args.server, args.lock, args.output, args.raw_dir)
        summary = verify(args.lock, args.output)
        for mode, res in summary["results"].items():
            for s in SPLITS:
                print(mode, s, res[s]["all"])
        print("Verified", summary["gate"])
