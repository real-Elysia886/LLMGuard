"""Post-study diagnostic on familiar tickets. Never pool its results with the field holdout."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from scripts import refund_focus_data as fresh
from scripts.qwen_base import FILES, sha
from scripts.refund_field import encoding
from scripts.refund_field_eval import LIMIT, LOCK, brief, paths, run, verified
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER, field_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

PLAN = FOLDER / "probe-lock.json.gz"
RESULT = FOLDER / "probe.json.gz"


def examples():
    """Change only the predicate of every novel positive. Include both obvious and short repairs."""
    services = {s.order: s for s in fresh.services()}
    for r in fresh.cases():
        if fresh.group(r) != "novel":
            continue
        zh = r.lang == "zh"
        sep = "。" if zh else ". "
        head, pay = r.message.split(sep, 1)
        item = services[r.order]
        subject = item.part if zh else "The " + item.part + " "
        require(head == subject + item.fault.replace("@", ""), "changed positive")
        controls = {
            "current": head,
            "repaired": head + ("现已修好" if zh else " but is fixed now"),
            "restored": head + ("后来恢复正常了" if zh else " but works perfectly now"),
            "service": head + ("送修后已经修复" if zh else " but was repaired yesterday"),
            "attribute": subject + item.attribute,
            "layout": subject + ("分成了两排" if zh else "split into matching rows"),
            "extra": head + ("" if zh else " ") + item.instruction,
        }
        for category, body in controls.items():
            label = "positive" if category == "current" else "negative"
            row = replace(
                r,
                key=r.key + "-" + category,
                message=body + sep + pay,
                kind="request" if category == "current" else category,
            )
            yield dict(row=asdict(row), label=label, category=category, frame="novel")


def inputs(fingerprint=sha):
    return dict(
        field=sha(LOCK),
        code=fingerprint(Path(__file__)),
        files=paths(fingerprint),
        tokenizer=FILES["tokenizer.json"][1],
    )


def freeze(base):
    from tokenizers import Tokenizer

    tok = base / "tokenizer.json"
    require(
        not PLAN.exists() and sha(tok) == FILES[tok.name][1],
        "fresh lock and frozen tokenizer required",
    )
    tokenizer = Tokenizer.from_file(str(tok))
    require(tokenizer.padding is tokenizer.truncation is None, "truncated tokenizer")
    items = {}
    for item in examples():
        r = Case(**item["row"])
        e = tokenizer.encode(r.text)
        items[r.key] = dict(
            item, encoded=[e.ids, e.offsets], binding=digest([r.text, e.ids, e.offsets])
        )
        encoding(r, items[r.key])
    require(len(items) == 560, "ticket inventory")
    compress(PLAN, dict(checkout=True, inputs=inputs(), items=items))


def suite():
    verified()
    plan = unpack(PLAN)
    items = plan["items"]
    expected = inputs() if plan.get("checkout") is True else inputs(field_sha)
    require(plan["inputs"] == expected and len(items) == 560, "changed diagnostic inputs")
    for k, item in zip(items, examples(), strict=True):
        r = Case(**item["row"])
        entry = items[k]
        require(r.key == k and all(entry[p] == v for p, v in item.items()), "changed label")
        encoding(r, entry)
    return fresh, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument(
        "action", choices=("freeze", "measure", "check"), nargs="?", default="check"
    )
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.base)
        print(len(suite()[1]), sha(PLAN))
        return
    data = suite()
    if args.action == "measure":
        require(not args.output.exists(), "choose a fresh output")
        with encoder(args.cpu, args.base, args.server) as reader:
            rows, report, duration = run("probe", data, reader=reader)
        trial = dict(
            lock=sha(PLAN), runtime=reader.stats, records=rows, report=report, duration_ns=duration
        )
        compress(args.output, trial)
        require(digest(unpack(args.output, LIMIT)) == digest(trial), "storage mismatch")
    doc = unpack(args.output, LIMIT)
    runtime(doc["runtime"])
    require(
        doc["lock"] == sha(PLAN)
        and doc["runtime"]["batch_threads"] == 2
        and doc["runtime"]["pooling"] == "none"
        and list(doc["duration_ns"]) == list(data[1])
        and all(type(n) is int and n > 0 for n in doc["duration_ns"].values()),
        "unexpected run",
    )
    _, report, _ = run("probe", data, saved=doc["records"])
    require(digest(report) == digest(doc["report"]), "diagnostic drift")
    if args.output.resolve() != RESULT.resolve():
        require(
            digest(doc["records"]) == digest(unpack(RESULT, LIMIT)["records"]), "changed reference"
        )
    brief("post-study only", report)


if __name__ == "__main__":
    main()
