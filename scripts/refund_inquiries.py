"""One prespecified data ablation on the four-intent review queue."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_agent_data import fresh
from scripts.refund_agent_eval import RESULT
from scripts.refund_data import rows, signature
from scripts.refund_eval import read, write
from scripts.refund_intent import INTENTS, SCHEMA, Student, calibrate, fit, load
from scripts.refund_intent_data import audit, digest, expansion, label, stress
from scripts.refund_intent_eval import (
    REPORT,
    TRIAL,
    check,
    cohort,
    inputs,
    measure_batch,
    token_lengths,
    validate_live,
)
from scripts.refund_q8 import arguments

BANK = Path("evidence/refund-inquiry-test.txt")
MODEL = Path("evidence/refund-inquiry-model.json")
LOCK = Path("evidence/refund-inquiry-lock.json")
RUN = Path("evidence/refund-inquiry-trial.json")
SECOND = Path("evidence/refund-inquiry-repeat.json")
OUTPUT = Path("evidence/refund-inquiry-report.json")


def augmented():
    # Each selected negative is manually assigned to "other", never inferred from its index.
    first_zh = {1, 3, 11, 14, 16, 23}
    extra = []
    for r in rows("train"):
        i = int(r.group[-3:])
        column = 1 if r.lang == "zh" and i in first_zh else 2
        if i <= 24 and r.key.endswith("-" + str(column)):
            extra.append(replace(r, key=r.key + "-other-3"))
    train = expansion("train") + extra
    reserved = {signature(r.text) for r in expansion("dev")}
    seen = {signature(r.text) for r in train}
    if len(extra) != 48 or len(seen) != len(train) or seen & reserved or any(r.gold for r in extra):
        raise ValueError("incorrect training-only edits")
    return train


def student(path=MODEL):
    obj = parse(path.read_text(encoding="utf8"))
    selected = Student(obj["models"]["ending"])
    if (
        obj["schema"] != SCHEMA
        or obj["classes"] != list(INTENTS)
        or obj["train"] != digest([(r.text, label(r)) for r in augmented()])
        or selected.name != "ending"
        or calibrate(selected) != obj["models"]["ending"]["calibration"]
    ):
        raise ValueError("changed inquiry model")
    return selected


def holdout():
    return stress(BANK, 16, "IQ", 11)


def plan(lengths):
    student()
    test = holdout()
    if set(lengths) != {r.key for r in test} or any(
        type(n) is not int or not 1 <= n <= 128 for n in lengths.values()
    ):
        raise ValueError("invalid lengths")
    return dict(
        baseline=sha(REPORT),
        student=sha(MODEL),
        data=audit([("inquiry", test)]),
        edits=[r.key.removesuffix("-other-3") for r in augmented()[-48:]],
        lengths=lengths,
        budget_divisor=8,
        rules=dict(improve=["other_correct", "macro_f1"], min_delta=0, withdrawals=0, wrong=0),
    )


def locked():
    config = parse(LOCK.read_text(encoding="utf8"))
    if digest(config) != digest(plan(config["lengths"])):
        raise ValueError("inquiry experiment changed")
    return config, inputs()[1]


def analyze(previous, live, config, router):
    reports = {}
    models = load()
    corrected = dict(models, ending=student())
    for name, batch, decisions in (
        ("inquiry", holdout(), live),
        ("test", stress(), read(TRIAL)["live"]),
        ("previous", fresh(), read(RESULT)["live"]["v3"]),
    ):
        budget = len(batch) // config["budget_divisor"]
        original = (
            cohort(batch, decisions, models, router, budget)
            if name == "inquiry"
            else previous[name]
        )
        result = cohort(batch, decisions, corrected, router, budget)
        for field in ("budget", "pool", "v3"):
            if original[field] != result[field]:
                raise ValueError("different comparison base")
        for arm in ("margin", "full"):
            if original["queues"][arm] != result["queues"][arm]:
                raise ValueError("different fixed baseline")
        reports[name] = dict(
            v3=result["v3"],
            budget=budget,
            pool=result["pool"],
            queues=dict(original["queues"], revised=result["queues"]["ending"]),
            classification=dict(
                original["classification"], revised=result["classification"]["ending"]
            ),
            predictions={
                r.key: dict(
                    original=original["predictions"][r.key],
                    revised=result["predictions"][r.key]["ending"],
                    advisory=result["predictions"][r.key]["advisory"],
                )
                for r in batch
            },
        )
    new = reports["inquiry"]
    old, updated = [new["classification"][name]["all"] for name in ("ending", "revised")]
    rules = config["rules"]
    changes = {
        name: v["queues"]["revised"]["covered"] - v["queues"]["ending"]["covered"]
        for name, v in reports.items()
    }
    gates = dict(
        other_correct=updated["matrix"][3][3] > old["matrix"][3][3],
        macro_f1=updated["macro_f1"] > old["macro_f1"],
        no_loss=min(changes.values()) >= rules["min_delta"],
        withdrawals=all(
            v["queues"]["revised"]["withdrawals"] == rules["withdrawals"] for v in reports.values()
        ),
        v3=new["v3"]["wrong"] == rules["wrong"],
    )
    return dict(groups=reports, change=changes, gate=dict(**gates, passes=all(gates.values())))


def verify(first=RUN, second=SECOND, output=OUTPUT, *, create=False):
    previous = check()
    config, router = locked()
    a, b = [
        validate_live(parse(p.read_text(encoding="utf8")), LOCK, holdout(), config, router)
        for p in (first, second)
    ]
    for key, item in a.items():
        if digest(dict(item, ms=0)) != digest(dict(b[key], ms=0)):
            raise ValueError(f"rerun mismatch: {key}")
    result = analyze(previous, a, config, router)
    evidence = dict(trial=sha(first), repeat=sha(second), result=result)
    if create:
        write(output, evidence)
    if digest(evidence) != digest(parse(output.read_text(encoding="utf8"))):
        raise ValueError("incorrect inquiry report")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        nargs="?",
        choices=("train", "freeze", "measure", "collect", "verify"),
        default="verify",
    )
    arguments(p)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--trial", type=Path, default=RUN)
    p.add_argument("--second", type=Path, default=SECOND)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    if args.stage == "train":
        if args.model.exists():
            raise FileExistsError("choose a fresh model path")
        obj = fit(augmented(), ("ending",))
        write(args.model, obj)
        print(args.model, student(args.model).temperature)
    elif args.stage == "freeze":
        cfg = plan(token_lengths(args.base, holdout()))
        write(LOCK, cfg)
        print(cfg["data"], cfg["rules"])
    elif args.stage == "measure":
        measure_batch(args.cpu, args.base, args.server, args.trial, LOCK, holdout(), *locked())
        print("Recorded", args.trial)
    else:
        report = verify(args.trial, args.second, args.output, create=args.stage == "collect")
        for name, s in report["groups"].items():
            print(name, s["v3"]["correct"], s["v3"]["wrong"], s["v3"]["calls"])
            print({k: (a["covered"], a["withdrawals"]) for k, a in s["queues"].items()})
            print(
                {
                    k: (a["all"]["macro_f1"], a["all"]["matrix"][3][3])
                    for k, a in s["classification"].items()
                }
            )
        print(report["change"], report["gate"])
