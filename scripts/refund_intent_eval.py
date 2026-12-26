"""Freeze, run, and independently reconstruct the fixed-capacity review experiment."""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

from llmguard.serde import parse
from scripts.qwen_base import FILES, sha
from scripts.refund_agent import AgentContext, Router, validate_decision
from scripts.refund_agent_data import fresh
from scripts.refund_agent_eval import MANIFEST, RESULT
from scripts.refund_agent_eval import verify as verify_routes
from scripts.refund_deploy import FROZEN, totals
from scripts.refund_eval import read, write
from scripts.refund_intent import ARMS, MODEL, SCHEMA, calibrate, contract, load, nll
from scripts.refund_intent_data import INTENTS, audit, digest, label, stress
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_trial import LOCK

PLAN = Path("evidence/refund-intent-lock.json")
TRIAL = Path("evidence/refund-intent-trial.json")
REPEAT = Path("evidence/refund-intent-repeat.json")
PRIORITY = ("margin", *ARMS)


def manifest(lengths):
    if set(lengths) != {r.key for r in stress()} or any(
        type(n) is not int or not 1 <= n <= 128 for n in lengths.values()
    ):
        raise ValueError("incorrect intent tokenization")
    trained = read(MODEL)["models"]
    for name, model in load().items():
        if model.name != name or trained[name]["calibration"] != calibrate(model):
            raise ValueError("changed dev temperature")
    return dict(
        schema=SCHEMA,
        model=sha(MODEL),
        v3=sha(MANIFEST),
        prior=sha(RESULT),
        data=audit(),
        lengths=lengths,
        budget_divisor=8,
        arms=list(PRIORITY),
        rules=dict(gain_over_both=True, withdrawals=0, wrong=0, macro_f1_floor="full"),
    )


def freeze(base):
    lengths = token_lengths(base, stress())
    plan = manifest(lengths)
    write(PLAN, plan)
    print(plan["data"], plan["rules"], max(lengths.values()))


def token_lengths(base, batch):
    from tokenizers import Tokenizer

    if sha(base / "tokenizer.json") != FILES["tokenizer.json"][1]:
        raise ValueError("incorrect tokenizer")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    lengths = {}
    for row in batch:
        ids = tokenizer.encode(row.text).ids
        if tokenizer.truncation is not None or ids[-1] != 151643:
            raise ValueError("incomplete sequence")
        lengths[row.key] = len(ids)
    return lengths


def inputs():
    plan = parse(PLAN.read_text(encoding="utf8"))
    if digest(plan) != digest(manifest(plan["lengths"])):
        raise ValueError("unexpected review plan")
    router = Router(read(LOCK))
    if router.model["screen"] != read(MANIFEST)["screen"]:
        raise ValueError("different routing threshold")
    return plan, router


def measure(cpu, base, server, path):
    measure_batch(cpu, base, server, path, PLAN, stress(), *inputs())


def measure_batch(cpu, base, server, path, lock, batch, plan, router):
    if path.exists():
        raise FileExistsError("use a fresh path")
    ref = read(FROZEN)
    fit = cpu / "fit.json"
    if sha(fit) != ref["fit"] or sha(server) != ref["runtime"]["server"]:
        raise ValueError("changed Q8 deployment")
    head = read(fit)["head"]
    live = {}
    with runtime(cpu, base, server, ref["build"]["gguf"]) as encoder:
        for row in batch:

            def tokens(text, item=row):
                ids = encoder.tokens(text)
                if text != item.text or len(ids) != plan["lengths"][item.key]:
                    raise ValueError("incorrect Q8 input")
                return ids

            start = time.perf_counter_ns()
            trace = router.route(
                row.message, AgentContext(), tokens, lambda ids: predict(encoder.embed(ids), head)
            )
            live[row.key] = dict(trace, ms=round((time.perf_counter_ns() - start) / 1e6, 4))
        raw = dict(plan=sha(lock), runtime=encoder.stats, live=live)
    # Persist the untouched timing and predictions before computing any quality gates.
    write(path, raw)


def performance(rows, results, name, student):
    cm = [[0] * 4 for _ in INTENTS]
    examples = []
    bins = [[] for _ in range(10)]
    errors = []
    for r in rows:
        pred = results[r.key][name]
        gold = INTENTS.index(label(r))
        actual = INTENTS.index(pred["intent"])
        cm[gold][actual] += 1
        examples.append((pred["logits"], gold))
        conf = pred["confidence"]
        bins[min(9, int(conf * 10))].append((conf, actual == gold))
        if actual != gold:
            errors.append((conf, r.key))
    f1 = []
    for j, row in enumerate(cm):
        f1.append(2 * row[j] / (sum(row) + sum(r[j] for r in cm)))
    ece = sum(abs(math.fsum(c - hit for c, hit in b)) for b in bins) / len(rows)
    return dict(
        n=len(rows),
        correct=len(rows) - len(errors),
        matrix=cm,
        macro_f1=round(math.fsum(f1) / 4, 6),
        ece10=round(ece, 6),
        nll_before=round(nll(examples, 1), 6),
        nll_after=round(nll(examples, student.temperature), 6),
        wrong_ids=[k for _, k in sorted(errors, reverse=True)],
    )


def rank(records, screen, arm, budget):
    """Accept no labels. Resolve ties by masked message only."""
    if arm not in PRIORITY or type(budget) is not int or budget < 0:
        raise ValueError("invalid review comparison")

    def score(record):
        if arm == "margin":
            trace = record["trace"]
            key = "teacher" if trace["path"] == "q8" else "student"
            return trace[key] - screen[key]
        return record[arm]["priority"]

    pool = [(k, v) for k, v in records.items() if v["advisory"]["review_pool"]]
    ordered = sorted(pool, key=lambda kv: (-score(kv[1]), kv[1]["masked"]))
    return [key for key, _ in ordered[:budget]]


def cohort(batch, live, models, router, budget):
    screen = router.model["screen"]
    records = {}
    for r in batch:
        advisory = contract(models["ending"], r.message, AgentContext(), live[r.key], screen)
        pred = {name: model.classify(r.text) for name, model in models.items()}
        if advisory["classification"] is not None and pred["ending"] != advisory["classification"]:
            raise ValueError("inconsistent shadow score")
        records[r.key] = dict(masked=r.text, trace=live[r.key], advisory=advisory, **pred)
    pool = [r for r in batch if records[r.key]["advisory"]["review_pool"]]
    eligible = {
        r.key for r in batch if live[r.key]["path"] in ("student", "q8") and not live[r.key]["keep"]
    }
    if eligible != {r.key for r in pool}:
        raise ValueError("unexpected review pool")
    queues = {}
    by_id = {r.key: r for r in batch}
    missed = sum(r.gold and not live[r.key]["keep"] for r in batch)
    for arm in PRIORITY:
        ids = rank(records, screen, arm, budget)
        positives = [k for k in ids if by_id[k].gold]
        queues[arm] = dict(
            ids=ids,
            covered=len(positives),
            missed_outside=missed - len(positives),
            positive_ids=positives,
            negative_ids=[k for k in ids if not by_id[k].gold],
            withdrawals=sum(label(by_id[k]) == "withdraw" for k in ids),
            by_path=dict(Counter(live[k]["path"] for k in positives)),
        )
    classification = {
        name: {
            lang: performance(
                [r for r in batch if lang == "all" or r.lang == lang], records, name, model
            )
            for lang in ("all", "zh", "en")
        }
        for name, model in models.items()
    }
    return dict(
        v3=totals(batch, live),
        pool=len(pool),
        budget=budget,
        queues=queues,
        classification=classification,
        # Classification of all rows is for diagnosis. The contract can skip host rows.
        predictions={
            k: {name: v[name] for name in ARMS} | {"advisory": v["advisory"]}
            for k, v in records.items()
        },
    )


def reconstruct(record):
    plan, router = inputs()
    live = validate_live(record, PLAN, stress(), plan, router)
    return report_for(live, plan, router)


def validate_live(record, lock, batch, plan, router):
    stats = record["runtime"]
    ref = read(FROZEN)["runtime"]
    live = record["live"]
    if (
        record["plan"] != sha(lock)
        or set(live) != set(plan["lengths"])
        or stats["threads"] != 2
        or stats["minimum_available_mib"] < 1024
        or any(stats[k] != ref[k] for k in ("tokenizers", "server"))
    ):
        raise ValueError("unexpected intent trial")
    for row in batch:
        trace = live[row.key]
        validate_decision(trace, router.model["screen"])
        replay = router.route(
            row.message,
            AgentContext(),
            lambda _, key=row.key: range(plan["lengths"][key]),
            lambda _, saved=trace: saved.get("teacher"),
        )
        if digest(dict(replay, ms=trace["ms"])) != digest(trace):
            raise ValueError(f"decision changed for {row.key}")
    return live


def report_for(live, plan, router):
    models = load()
    report = {}
    for name, batch, predictions in (
        ("test", stress(), live),
        ("previous", fresh(), read(RESULT)["live"]["v3"]),
    ):
        report[name] = cohort(
            batch, predictions, models, router, len(batch) // plan["budget_divisor"]
        )
    test = report["test"]
    q = test["queues"]
    c = test["classification"]
    rules = plan["rules"]
    checks = dict(
        gain=q["ending"]["covered"] > max(q[a]["covered"] for a in ("margin", "full")),
        withdrawals=q["ending"]["withdrawals"] == rules["withdrawals"],
        quality=c["ending"]["all"]["macro_f1"] >= c[rules["macro_f1_floor"]]["all"]["macro_f1"],
        v3=test["v3"]["wrong"] == rules["wrong"],
    )
    report["gate"] = dict(**checks, passes=all(checks.values()))
    return report


REPORT = Path("evidence/refund-intent-report.json")


def check(original=TRIAL, second=REPEAT, output=REPORT, *, create=False):
    verify_routes()
    report = None
    for path in (original, second):
        obj = parse(path.read_text(encoding="utf8"))
        current = reconstruct(obj)
        if report is None:
            report = current
            first = obj["live"]
        else:
            for k, v in obj["live"].items():
                if digest(dict(v, ms=0)) != digest(dict(first[k], ms=0)):
                    raise ValueError(f"different live decision {k}")
            for field in ("latency", "reviewed"):
                current["test"]["v3"][field] = report["test"]["v3"][field]
            if digest(current) != digest(report):
                raise ValueError("different intent result")
    evidence = dict(original=sha(original), repeat=sha(second), results=report)
    if create:
        write(output, evidence)
    if digest(parse(output.read_text(encoding="utf8"))) != digest(evidence):
        raise ValueError("changed review report")
    return report


def brief(report):
    for name in ("test", "previous"):
        s = report[name]
        print(name, "pool", s["pool"], "budget", s["budget"], s["v3"])
        print({a: (v["covered"], v["withdrawals"]) for a, v in s["queues"].items()})
        print(
            {
                a: {k: v for k, v in p["all"].items() if k != "wrong_ids"}
                for a, p in s["classification"].items()
            }
        )
    print(report["gate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument(
        "stage", nargs="?", choices=("freeze", "measure", "collect", "verify"), default="verify"
    )
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--second", type=Path, default=REPEAT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze(args.base)
    elif args.stage == "measure":
        measure(args.cpu, args.base, args.server, args.trial)
        brief(reconstruct(read(args.trial)))
    else:
        brief(check(args.trial, args.second, args.report, create=args.stage == "collect"))
