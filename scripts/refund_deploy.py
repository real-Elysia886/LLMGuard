"""Freeze and independently replay the CPU comparison. No ML packages needed to verify."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import Counter
from pathlib import Path

from scripts.qwen_base import REVISION, sha
from scripts.refund_corrections import STRATA, corpus, corrections
from scripts.refund_data import FOLLOWUP, rows
from scripts.refund_eval import read, write
from scripts.refund_metrics import counts, paired
from scripts.refund_policy import preview
from scripts.refund_q8 import arguments
from scripts.refund_review import LOCK, REPORT, actions, screen, verify
from scripts.refund_student import score

FROZEN = Path("evidence/refund-deploy-lock.json")
RESULT = Path("evidence/refund-deploy.json")
MODES = ("q8", "cautious")


def groups():
    return {**{s: rows(s) for s in FOLLOWUP}, "corrections": corrections()}


def freeze(cpu, base):
    from tokenizers import Tokenizer

    from scripts.qwen_base import FILES
    from scripts.refund_gguf import MODEL

    record = read(cpu / "fit.json")
    tok = base / "tokenizer.json"
    if sha(tok) != FILES[tok.name][1] or sha(cpu / MODEL) != record["build"]["gguf"]:
        raise ValueError("weights or tokenizer changed")
    tokenizer = Tokenizer.from_file(str(tok))
    if tokenizer.truncation is not None:
        raise ValueError("truncation must be disabled")
    lengths = {}
    for items in groups().values():
        for r in items:
            ids = tokenizer.encode(r.text).ids
            if ids[-1] != 151643 or (r.group.startswith("long-") != (len(ids) > 128)):
                raise ValueError("unexpected token sequence")
            lengths[r.key] = len(ids)
    obj = dict(
        schema="llmguard.deploy.v1",
        source=sha(LOCK),
        baseline=sha(REPORT),
        data=corpus(),
        fit=sha(cpu / "fit.json"),
        lengths=lengths,
        **{k: v for k, v in record.items() if k != "head"},
    )
    validate(obj)
    return obj


def validate(obj):
    if (
        obj["schema"] != "llmguard.deploy.v1"
        or obj["source"] != sha(LOCK)
        or obj["baseline"] != sha(REPORT)
        or obj["data"] != corpus()
    ):
        raise ValueError("unrecognized data or source")
    source = read(LOCK)
    baseline = read(REPORT)
    verify(source, baseline)
    run = source["runs"]["edited"]
    training = run["training"]
    if (
        obj["build"]["adapter"] != training["adapter"]
        or obj["build"]["base"] != REVISION
        or obj["build"]["merged_projections"] != 8
        or obj["train_sha256"] != training["train_sha256"]
        or obj["train"] != training["train"]
        or obj["dev"] != len(run["calibration"])
        or obj["runtime"]["threads"] != 2
    ):
        raise ValueError("mismatched training or build")
    if (
        screen(obj["calibration"]) != obj["screen"]
        or obj["screen"]["student"] != run["screen"]["student"]
    ):
        raise ValueError("calibration mismatch")
    for r in rows("dev"):
        if r.route()[0] != "host":
            expected = run["calibration"][r.key]["distilled"]
            if (
                score(obj["student"], r.text) != expected
                or obj["calibration"][r.key]["distilled"] != expected
            ):
                raise ValueError("student changed")
    old = {}
    lengths = obj["lengths"]
    data = groups()
    if set(lengths) != {r.key for group in data.values() for r in group}:
        raise ValueError("incorrect length keys")
    for split, items in data.items():
        for r in items:
            n = lengths[r.key]
            if type(n) is not int or n < 1 or (n > 128) != r.group.startswith("long-"):
                raise ValueError("unexpected input length")
            if split in FOLLOWUP:
                prev = baseline["scores"][split][r.key]
                old[r.key] = actions(r, prev, source["runs"])["both"][0]
                if prev and (
                    n != prev["tokens"]
                    or score(obj["student"], r.text) != prev["edited"]["distilled"]
                ):
                    raise ValueError("changed input or screen")
    return old


def latency(times):
    if not times:
        return None
    if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in times):
        raise ValueError("invalid timing")
    return dict(
        n=len(times),
        p50_ms=round(statistics.median(times), 4),
        p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        max_ms=max(times),
    )


def totals(items, traces):
    batch = [traces[r.key] for r in items]
    return dict(
        **counts([(r.gold, traces[r.key]["keep"]) for r in items]),
        calls=sum(t["calls"] for t in batch),
        tokens=sum(t["tokens"] for t in batch),
        paths=dict(Counter(t["path"] for t in batch)),
        wrong_ids=[r.key for r in items if not r.gold and traces[r.key]["keep"]],
        latency=latency([t["ms"] for t in batch]),
        reviewed=latency([t["ms"] for t in batch if t["calls"]]),
    )


def compare(items, ref, other):
    changed = [r for r in items if ref[r.key] != other[r.key]["keep"]]
    return dict(
        changed=[r.key for r in changed],
        lost=sum(r.gold and ref[r.key] for r in changed),
        gained=sum(r.gold and not ref[r.key] for r in changed),
        prevented=sum(not r.gold and ref[r.key] for r in changed),
        introduced=sum(not r.gold and not ref[r.key] for r in changed),
    )


def replay(r, trace, lock, mode):
    def tokens(text):
        if text != r.text:
            raise ValueError("masked input changed")
        return range(lock["lengths"][r.key])

    expected = preview(
        r.message, lock, tokens, lambda ids: trace.get("teacher"), cautious=mode == "cautious"
    )
    if (
        trace != dict(expected, ms=trace["ms"])
        or type(trace["keep"]) is not bool
        or type(trace["calls"]) is not int
        or type(trace["tokens"]) is not int
    ):
        raise ValueError(f"decision mismatch {r.key}")


def summarize(lock, live):
    old = validate(lock)
    data = groups()
    items = [r for group in data.values() for r in group]
    if set(live) != set(MODES) or any(
        set(batch) != {r.key for r in items} for batch in live.values()
    ):
        raise ValueError("incomplete run")
    results = {}
    for mode, trace in live.items():
        for r in items:
            replay(r, trace[r.key], lock, mode)
            base = live["q8"][r.key]
            if trace[r.key]["calls"] > base["calls"] or (
                trace[r.key]["path"] != "manual" and trace[r.key]["keep"] != base["keep"]
            ):
                raise ValueError("control should only remove calls")
        overall = totals(items, trace)
        results[mode] = {"all": overall}
        for split, batch in data.items():
            stats = {"all": totals(batch, trace)}
            for lang in ("zh", "en"):
                stats[lang] = totals([r for r in batch if r.lang == lang], trace)
            if split in FOLLOWUP:
                stats["vs_bf16"] = compare(batch, old, trace)
                stats["recall_change"] = paired(
                    [(r.group, old[r.key], trace[r.key]["keep"]) for r in batch if r.gold]
                )
            else:
                stats["strata"] = {
                    s: totals([r for r in batch if r.group.startswith(s + "-")], trace)
                    for s in STRATA
                }
            if mode == "cautious":
                stats["vs_q8"] = compare(
                    batch, {r.key: live["q8"][r.key]["keep"] for r in batch}, trace
                )
            results[mode][split] = stats
        # Require every split to meet the hot end-to-end latency target.
        checks = dict(
            no_wrong=overall["wrong"] == 0,
            retained=results[mode]["followup"]["all"]["correct"] >= 26,
            p95=max(results[mode][s]["all"]["latency"]["p95_ms"] for s in data) <= 500,
        )
        results[mode]["gate"] = dict(**checks, passes=all(checks.values()))
    return results


def audit(path=FROZEN, report=RESULT):
    lock, record = read(path), read(report)
    if (
        record["lock"] != sha(path)
        or record["runtime"]["server"] != lock["runtime"]["server"]
        or record["runtime"]["threads"] != 2
        or record["runtime"]["minimum_available_mib"] < 1024
    ):
        raise ValueError("wrong lock, server or resources")
    summary = summarize(lock, record["live"])
    if summary != record["summary"]:
        raise ValueError("results differ")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["freeze", "evaluate", "verify"], nargs="?", default="verify")
    arguments(p)
    p.add_argument("--lock", type=Path, default=FROZEN)
    p.add_argument("--report", type=Path, default=RESULT)
    p.add_argument("--raw-dir", type=Path)
    args = p.parse_args()
    if args.step == "freeze":
        obj = freeze(args.cpu, args.base)
        write(args.lock, obj)
        print("Locked", obj["screen"], obj["data"]["corrections"])
    else:
        if args.step == "evaluate":
            from scripts.refund_live import evaluate

            evaluate(args.cpu, args.base, args.server, args.lock, args.report, args.raw_dir)
        for mode, result in audit(args.lock, args.report).items():
            for split in groups():
                print(mode, split, result[split]["all"])
            print(mode, result["gate"])
