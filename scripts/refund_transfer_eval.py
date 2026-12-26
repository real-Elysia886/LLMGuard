"""Freeze or run the transfer trial with a resumable, append-only observation journal."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from llmguard.serde import parse
from scripts.qwen_base import FILES, sha
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, ROOT
from scripts.refund_shift_eval import PLAN as OLD_PLAN
from scripts.refund_shift_eval import TRIAL as OLD_TRIAL
from scripts.refund_shift_eval import compress, one, require, totals, verified
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_shift_transfer import BINARY, CONFIG, MODEL, VECTORS, partitions
from scripts.refund_transfer import ARMS, DEFAULT, Readouts, TransferAgent
from scripts.refund_transfer_data import SOURCE, TOPICS, save
from scripts.refund_transfer_testset import BANK, TEST, audit, groups

PLAN = DATA / "refund-transfer-lock.json"
TRIAL = DATA / "refund-transfer-live.json.gz"


def development():
    agent = TransferAgent()
    reader = Readouts(read(BINARY)["head"])
    summary = {}
    for name, samples in partitions().items():
        if not name.endswith("_dev"):
            continue
        out = {}
        for r, v, item in samples:
            plan, _ = agent.plan(r.message, lambda _, n=item["n"]: [0] * n)
            score = reader(v) if plan["need"] else None
            out[r.key] = dict(plan=plan, arms=agent.results(plan, score))
        rows = [r for r, _, _ in samples]
        summary[name] = {arm: totals(rows, out, arm) for arm in ARMS}
    return summary


def manifest(lengths):
    original = verified()
    keys = {r.key for part in groups().values() for r in part}
    require(
        set(lengths) == keys
        and all(type(n) is int and n > 0 for n in lengths.values())
        and all(lengths[k] == v for k, v in original["lengths"].items()),
        "lengths",
    )
    files = [
        OLD_PLAN,
        OLD_TRIAL,
        BINARY,
        CONFIG,
        MODEL,
        VECTORS,
        SOURCE,
        TOPICS,
        BANK,
        TEST,
        FROZEN,
        ROOT / "docs" / "refund-transfer-goal.md",
        *(
            ROOT / "scripts" / f"{s}.py"
            for s in (
                "refund_transfer",
                "refund_transfer_data",
                "refund_shift_transfer",
                "refund_transfer_testset",
                "refund_agent",
                "refund_policy",
                "refund_context",
                "refund_inquiries",
                "refund_q8",
            )
        ),
        *(ROOT / "llmguard" / f"{s}.py" for s in ("ledger", "guard", "utterance", "agent")),
    ]
    return dict(
        schema="llmguard.transfer.trial.v1",
        files={s.resolve().relative_to(ROOT).as_posix(): sha(s) for s in files},
        cuts=DEFAULT,
        groups=audit(),
        arms=list(ARMS),
        development=development(),
        lengths=lengths,
        targets=dict(
            positive_opportunities=["fresh", "paired"],
            retained="fresh",
            wrong=0,
            withdraw_asks=0,
            previous_other_asks=0,
            threads=2,
            max_calls=1,
            max_tokens=128,
            p95_ms=500,
        ),
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer revision")
    tok = Tokenizer.from_file(str(path))
    require(tok.truncation is None, "truncated inputs")
    lengths = {r.key: len(tok.encode(r.text).ids) for part in groups().values() for r in part}
    plan = manifest(lengths)
    save(PLAN, plan)
    print(len(lengths), max(lengths.values()), plan["development"]["support_dev"]["guarded"])


def verify_plan():
    p = read(PLAN)
    require(digest(manifest(p["lengths"])) == digest(p), "different transfer plan")
    return p


def resume(path, stamp):
    records = {}
    interruptions = []
    runs = {}
    if path.exists():
        with path.open(encoding="utf8") as f:
            for line in f:
                item = parse(line)
                require(item["plan"] == stamp, "different journal")
                k = item["key"]
                require(k not in records, "duplicate journal row")
                if "interrupted" in item:
                    interruptions.append(item)
                    continue
                records[k] = item["record"]
                run = item["run"]
                runs[run] = item["runtime"]
    return records, interruptions, runs


def measure(args):
    collect_trial(args, verify_plan(), TransferAgent(), PLAN, groups())


def collect_trial(args, plan, agent, lock, cohorts):
    require(not args.output.exists(), "provide a fresh output")
    path = args.journal or args.output.with_suffix(".partial")
    path.parent.mkdir(exist_ok=True, parents=True)
    stamp = sha(lock)
    records, interruptions, runs = resume(path, stamp)
    require(set(records) <= set(plan["lengths"]), "unknown key")
    run = str(len(runs) + 1)
    with (
        encoder_for(args.cpu, args.base, args.server) as (enc, binary),
        path.open("a", encoding="utf8") as journal,
    ):
        require(binary == read(BINARY)["head"], "binary readout")
        reader = Readouts(binary)
        for name, part in cohorts.items():
            for r in part:
                if r.key in records:
                    continue
                calls = []
                errors = []

                def infer(ids, calls=calls, errors=errors):
                    try:
                        v = enc.embed(ids)
                        calls.append(v)
                        return reader(v)
                    except (ValueError, TypeError, ArithmeticError, OSError, RuntimeError) as exc:
                        errors.append(type(exc).__name__)
                        if str(exc).startswith("resource stop at "):
                            errors.append(str(exc))
                        raise

                row = one(agent, r, plan["lengths"][r.key], enc.tokens, infer)
                item = dict(plan=stamp, run=run, key=r.key, runtime=enc.stats)
                if row["reason"] == "model_failure":
                    print(
                        json.dumps(dict(item, interrupted=row, errors=errors)),
                        file=journal,
                        flush=True,
                    )
                    raise RuntimeError(f"stopped at {r.key}, retained journal")
                require(len(calls) == row["calls"] <= 1, "unexpected calls")
                if "plan" not in row:
                    require(
                        row["action"] == "discard"
                        and not calls
                        and row["reason"] in ("amount", "scope", "balance"),
                        "host decision",
                    )
                if calls:
                    row["vector"] = base64.b64encode(PACK.pack(*calls[0])).decode("ascii")
                records[r.key] = row
                runs[run] = enc.stats
                print(json.dumps(dict(item, record=row), allow_nan=False), file=journal, flush=True)
                if len(records) % 250 == 0:
                    print(
                        len(records),
                        "rows, available MiB",
                        enc.stats["minimum_available_mib"],
                        flush=True,
                    )
            print(name, len(part), sum(records[r.key]["calls"] for r in part), flush=True)
    require(set(records) == set(plan["lengths"]), "incomplete")
    compress(args.output, dict(plan=stamp, runs=runs, interruptions=interruptions, records=records))
    print("Saved", args.output, len(records), "interruptions", len(interruptions))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "check", "measure"))
    p.add_argument("--journal", type=Path)
    p.add_argument("--output", type=Path, default=TRIAL)
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args.base)
    elif args.action == "measure":
        measure(args)
    else:
        print(verify_plan()["groups"])


if __name__ == "__main__":
    main()
