"""Control for the ambiguous currency token in the Chinese separation diagnostic.

Only the predicates change. No scores, thresholds or other prior results are used.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from scripts import refund_separation as source
from scripts.qwen_base import FILES, sha
from scripts.refund_field import encoding
from scripts.refund_field_eval import LIMIT, brief, run
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

PLAN = FOLDER / "perforation-lock.json.gz"
RESULT = FOLDER / "perforation.json.gz"


def build():
    inv, prior = source.suite()
    items = {}
    for k, entry in prior.items():
        r = Case(**entry["row"])
        if r.lang != "zh":
            continue
        text = (
            r.message.replace("分开了", "断开了")
            .replace("本身就分成了两排", "本身就排成了两行")
            .replace("按图分成两排", "按图排成两排")
        )
        require(
            ("分" not in text or "分" in text.split("就")[0]) and (text == r.message) == r.gold,
            "pairing",
        )
        items[k] = dict(
            row=asdict(replace(r, message=text)),
            **{key: entry[key] for key in ("category", "frame", "label")},
        )
    require(len(items) == 108, "changed Chinese inventory")
    return inv, items


def binding():
    return dict(parent=sha(source.PLAN), script=sha(Path(__file__)))


def freeze(base):
    from tokenizers import Tokenizer

    f = base / "tokenizer.json"
    require(not PLAN.exists() and sha(f) == FILES[f.name][1], "pinned tokenizer required")
    tok = Tokenizer.from_file(str(f))
    require(tok.padding is tok.truncation is None, "changed tokenizer")
    _, items = build()
    for item in items.values():
        r = Case(**item["row"])
        enc = tok.encode(r.text)
        item.update(encoded=[enc.ids, enc.offsets], binding=digest([r.text, enc.ids, enc.offsets]))
        encoding(r, item)
    compress(PLAN, dict(files=binding(), items=items))


def suite():
    data = unpack(PLAN)
    inv, expected = build()
    require(
        data["files"] == binding() and list(data["items"]) == list(expected), "control inventory"
    )
    for key, item in data["items"].items():
        require(
            dict(expected[key], encoded=item["encoded"], binding=item["binding"]) == item,
            "case drift",
        )
        encoding(Case(**item["row"]), item)
    return inv, data["items"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument(
        "action", choices=("freeze", "measure", "check"), default="check", nargs="?"
    )
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.base)
        print(sha(PLAN), len(suite()[1]))
        return
    data = suite()
    if args.action == "measure":
        require(not args.output.exists(), "new destination required")
        with encoder(args.cpu, args.base, args.server) as reader:
            rows, report, ns = run("perforation", data, reader=reader)
        trial = dict(
            lock=sha(PLAN), records=rows, runtime=reader.stats, report=report, duration_ns=ns
        )
        compress(args.output, trial)
        require(digest(trial) == digest(unpack(args.output, LIMIT)), "storage drift")
    doc = unpack(args.output, LIMIT)
    runtime(doc["runtime"])
    require(
        doc["lock"] == sha(PLAN)
        and doc["runtime"]["pooling"] == "none"
        and doc["runtime"]["batch_threads"] == 2
        and list(doc["duration_ns"]) == list(data[1])
        and all(type(n) is int and n > 0 for n in doc["duration_ns"].values()),
        "invalid run",
    )
    _, report, _ = run("perforation", data, saved=doc["records"])
    require(digest(doc["report"]) == digest(report), "report drift")
    if args.output.resolve() != RESULT.resolve():
        require(digest(doc["records"]) == digest(unpack(RESULT, LIMIT)["records"]), "trial drift")
    brief("Chinese diagnostic only", report)


if __name__ == "__main__":
    main()
