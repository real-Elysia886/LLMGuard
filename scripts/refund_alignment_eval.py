"""Third trial. Lock all inputs and the full policy before producing any predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_alignment import ARMS, LIMITS, AlignmentAgent
from scripts.refund_alignment_data import BANK, TEST, audit, cohorts
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, ROOT
from scripts.refund_shift_eval import require, totals
from scripts.refund_shift_transfer import BINARY, partitions
from scripts.refund_topic import MODEL, verify
from scripts.refund_transfer import Readouts
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import PLAN as PRIOR
from scripts.refund_transfer_eval import TRIAL as PRIOR_TRIAL
from scripts.refund_transfer_eval import collect_trial

PLAN = DATA / "refund-alignment-lock.json"
TRIAL = DATA / "refund-alignment-live.json.gz"
NEW = ("bilingual", "external", "main", "paraphrase", "history")
GOAL = dict(
    primary="main",
    beat=["previous", "transfer"],
    bilingual="previous",
    correct_min=1,
    zero_false=True,
    zero_withdraw_asks=True,
    zero_regression_asks=True,
    zero_unrelated_asks=True,
    threads=2,
    max_calls=1,
    tokens=128,
    p95_ms=500,
)


def development():
    ag = AlignmentAgent()
    reader = Readouts(read(BINARY)["head"])
    report = {}
    for name, part in partitions().items():
        if not name.endswith("_dev"):
            continue
        out = {}
        for r, v, item in part:
            plan, _ = ag.plan(r.message, lambda _, n=item["n"]: [1] * n)
            out[r.key] = dict(plan=plan, arms=ag.results(plan, reader(v) if plan["need"] else None))
        rows = [r for r, _, _ in part]
        table = {arm: totals(rows, out, arm) for arm in ARMS}
        for arm in ("previous", "transfer", "no_topic"):
            table[arm]["calls"] = sum(v["plan"].get("eligible", False) for v in out.values())
        report[name] = table
    return report


def provenance():
    paths = [
        BANK,
        TEST,
        MODEL,
        PRIOR,
        PRIOR_TRIAL,
        ROOT / "docs" / "refund-alignment-goal.md",
        *(
            ROOT / "scripts" / f"{s}.py"
            for s in (
                "refund_alignment",
                "refund_alignment_data",
                "refund_topic",
                "refund_shift",
                "refund_shift_eval",
                "refund_shift_fit",
                "refund_transfer_eval",
                "refund_transfer_check",
                "refund_transfer_host",
                "refund_shift_host",
                "refund_alignment_eval",
                "refund_intent",
                "refund_trial",
                "refund_transfer",
                "refund_transfer_data",
                "refund_transfer_testset",
            )
        ),
    ]
    for k, h in read(PRIOR)["files"].items():
        require(sha(ROOT / k) == h, "transfer dependency " + k)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def manifest(lengths):
    data = cohorts()
    require(
        set(lengths) == {r.key for part in data.values() for r in part}
        and all(type(v) is int and v > 0 for v in lengths.values())
        and all(lengths[k] == v for k, v in read(PRIOR)["lengths"].items()),
        "token lengths",
    )
    verify()
    return dict(
        schema="llmguard.alignment.lock.v1",
        files=provenance(),
        goals=GOAL,
        definitions=audit(),
        arms=list(ARMS),
        limits=LIMITS,
        dev=development(),
        lengths=lengths,
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer revision")
    tok = Tokenizer.from_file(str(path))
    require(tok.truncation is None, "truncated")
    lengths = {r.key: len(tok.encode(r.text).ids) for part in cohorts().values() for r in part}
    plan = manifest(lengths)
    save(PLAN, plan)
    print(len(lengths), max(lengths.values()), plan["dev"]["support_dev"]["guarded"])


def verify_plan():
    plan = read(PLAN)
    require(digest(manifest(plan["lengths"])) == digest(plan), "trial inputs")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "measure", "check"))
    p.add_argument("--journal", type=Path)
    p.add_argument("--output", type=Path, default=TRIAL)
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args.base)
    elif args.action == "measure":
        collect_trial(args, verify_plan(), AlignmentAgent(), PLAN, cohorts())
    else:
        print(verify_plan()["definitions"])
