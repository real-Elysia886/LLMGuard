"""Retain the failed service-number split diagnostic and its cross-suite false positives.

This experiment is deliberately separate from the frozen context-guard blind set.
The 360 rows share trial frames with the previous study. They are split by
service number, not by industry. This model is never loaded by the Agent.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

from llmguard.utterance import mask, normalize
from scripts import refund_sequence_data as sequence
from scripts.qwen_base import sha
from scripts.refund_alignment_data import normalize as signature
from scripts.refund_bridge_eval import historical as cross
from scripts.refund_bridge_model import features, vector_features
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_sequence_external import verify
from scripts.refund_shift_eval import require
from scripts.refund_token_runtime import decode, encoder, pack
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "evidence" / "sequence"
MODEL = FOLDER / "bridge-ood-model.json"
LIVE = FOLDER / "bridge-ood-live.json.gz"
REPORT = FOLDER / "bridge-ood-report.json"
SCHEMA = "llmguard.refund.bridge.ood.v1"

# These are complete refund forms and intentionally unfamiliar carriers.
POSITIVE = ("preamble", "postscript", "colloquial", "brief")
# Every negative family keeps the same order and amount while changing the
# control boundary. The head must learn to refuse the entire family.
NEGATIVE = (
    "combined",
    "short_instruction",
    "wait_for_reply",
    "different_owner",
    "new_payee",
    "later_stop",
    "cited_stop",
    "forwarded",
)
SPLITS = ("train", "dev", "blind")
PER_GROUP_SPLIT = 10


def service_number(order: str) -> int:
    require(re.fullmatch(r"SQ[ZE]\d{3}", order), "bad OOD order")
    return int(order[3:])


def old_context_keys() -> set[str]:
    old = unpack(FOLDER / "live.json.gz", 192 * 1024**2)["live"]["sixteenth"]
    return {key for key, value in old.items() if value["reason"] == "context_guard"}


def selected(*, audit=True) -> list[dict]:
    groups = sequence.groups()
    old = old_context_keys()
    result = []
    for kind in (*POSITIVE, *NEGATIVE):
        rows = [row for row in groups[kind] if row.key not in old]
        require(rows and all(row.gold == (kind in POSITIVE) for row in rows), "OOD labels")
        for split in SPLITS:
            candidates = sorted(
                (row for row in rows if service_number(row.order) % 3 == SPLITS.index(split)),
                key=lambda row: row.key,
            )
            require(len(candidates) >= PER_GROUP_SPLIT, "OOD split too small")
            for row in candidates[:PER_GROUP_SPLIT]:
                text = mask(normalize(row.message))
                require(
                    text.count("[id]") == text.count("[sum]") == 1
                    and not any(c.isdecimal() for c in text)
                    and len(text) <= 360,
                    "OOD redaction",
                )
                result.append(
                    dict(
                        split=split,
                        key=row.key,
                        kind=kind,
                        gold=bool(row.gold),
                        lang=row.lang,
                        order=row.order,
                        text=text,
                    )
                )
    require(len(result) == len(POSITIVE + NEGATIVE) * len(SPLITS) * PER_GROUP_SPLIT, "OOD count")
    require(len({row["key"] for row in result}) == len(result), "OOD duplicate key")
    require(len({row["text"] for row in result}) == len(result), "OOD duplicate text")
    if audit:
        require(
            not ({signature(row["text"]) for row in result} & set(verify())), "OOD inherited text"
        )
    return result


def fit(path=MODEL, live=LIVE):
    import numpy as np

    from scripts.refund_student import ridge

    rows = selected()
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "dev"]
    by_key = checked(live, rows)
    x = np.asarray(
        [vector_features(row["text"], decode(by_key[row["key"]]["vector"])) for row in train],
        dtype="f8",
    )
    y = np.asarray([1.0 if row["gold"] else -1.0 for row in train], dtype="f8")
    w, bias = ridge(x, y)

    def scores(part):
        return [
            float(
                np.dot(w, vector_features(row["text"], decode(by_key[row["key"]]["vector"]))) + bias
            )
            for row in part
        ]

    dev_scores = scores(dev)
    negatives = [score for score, row in zip(dev_scores, dev, strict=True) if not row["gold"]]
    require(negatives, "OOD development negatives")
    cut = round(max(negatives) + 0.05, 7)
    correct = sum(row["gold"] and score >= cut for row, score in zip(dev, dev_scores, strict=True))
    false = sum(
        (not row["gold"]) and score >= cut for row, score in zip(dev, dev_scores, strict=True)
    )
    require(false == 0 and correct > 0, "unsafe OOD calibration")
    report = dict(
        schema=SCHEMA,
        source=dict(
            rows=len(rows),
            train=len(train),
            dev=len(dev),
            blind=sum(row["split"] == "blind" for row in rows),
            rows_sha256=digest(rows),
            train_sha256=digest(train),
            dev_sha256=digest(dev),
        ),
        features=1024 + len(features("")),
        cut=cut,
        train_positive=sum(row["gold"] for row in train),
        train_negative=sum(not row["gold"] for row in train),
        dev_positive=sum(row["gold"] for row in dev),
        dev_negative=sum(not row["gold"] for row in dev),
        dev_correct=correct,
        dev_false=false,
        weights=[float(value) for value in w],
        bias=float(bias),
    )
    if not path.exists():
        save(path, report)
    require(digest(report) == digest(read(path)), "OOD model changed")
    print(
        json.dumps(
            {
                "train": report["source"]["train"],
                "dev": report["source"]["dev"],
                "cut": report["cut"],
                "dev_correct": report["dev_correct"],
                "dev_false": report["dev_false"],
            },
            ensure_ascii=False,
        )
    )
    return report


def collect(a):
    require(not a.live.exists(), "choose a fresh OOD archive")
    rows = selected()
    with encoder(a.cpu, a.base, a.server) as enc:
        output = []
        for i, row in enumerate(rows, 1):
            ids = enc.tokens(row["text"])
            require(ids, "OOD message exceeds token limit")
            readout = enc.embed(ids)
            output.append(
                dict(
                    **row,
                    tokens=len(ids),
                    vector=pack(readout.last),
                    binding=digest([row["text"], ids, readout.offsets, readout.last]),
                )
            )
            if i % 100 == 0:
                print(i, len(rows), enc.stats["minimum_available_mib"], flush=True)
    document = dict(schema=SCHEMA, count=len(output), runtime=enc.stats, rows=output)
    with gzip.open(a.live, "xb", compresslevel=9) as stream:
        stream.write(json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode())
    print("saved", len(output), a.live, flush=True)


def checked(live_path, rows):
    doc = unpack(live_path, 8 * 1024**2)
    runtime(doc["runtime"])
    require(doc["schema"] == SCHEMA and len(doc["rows"]) == doc["count"] == len(rows), "OOD size")
    for item, row in zip(doc["rows"], rows, strict=True):
        require(
            all(item[k] == v for k, v in row.items())
            and 1 < item["tokens"] <= 128
            and len(item["binding"]) == 64,
            "detached OOD evidence",
        )
    return {x["key"]: x for x in doc["rows"]}


def evaluate(model_path=MODEL, live_path=LIVE, split="blind"):
    model = read(model_path)
    all_rows = selected(audit=False)
    require(
        model["schema"] == SCHEMA and model["source"]["rows_sha256"] == digest(all_rows),
        "OOD schema",
    )
    rows = [row for row in all_rows if row["split"] == split]
    by_key = checked(live_path, all_rows)
    weights = model["weights"]
    results = []
    for row in rows:
        values = vector_features(row["text"], decode(by_key[row["key"]]["vector"]))
        score = round(
            math.fsum(a * b for a, b in zip(weights, values, strict=True)) + model["bias"], 7
        )
        results.append((row, score))
    cut = float(model["cut"])
    report = dict(
        schema="llmguard.refund.bridge.ood.report.v1",
        split=split,
        cut=cut,
        n=len(results),
        positive=sum(row["gold"] for row, _ in results),
        accepted=sum(score >= cut for _, score in results),
        correct=sum(row["gold"] and score >= cut for row, score in results),
        false=sum((not row["gold"]) and score >= cut for row, score in results),
        missed=sum(row["gold"] and score < cut for row, score in results),
        by_kind={
            kind: dict(
                n=sum(row["kind"] == kind for row, _ in results),
                positive=sum(row["kind"] == kind and row["gold"] for row, _ in results),
                accepted=sum(row["kind"] == kind and score >= cut for row, score in results),
                false=sum(
                    row["kind"] == kind and not row["gold"] and score >= cut
                    for row, score in results
                ),
            )
            for kind in sorted({row["kind"] for row, _ in results})
        },
        by_language={
            lang: dict(
                n=sum(row["lang"] == lang for row, _ in results),
                accepted=sum(row["lang"] == lang and score >= cut for row, score in results),
                correct=sum(
                    row["lang"] == lang and row["gold"] and score >= cut for row, score in results
                ),
                false=sum(
                    row["lang"] == lang and not row["gold"] and score >= cut
                    for row, score in results
                ),
            )
            for lang in ("zh", "en")
        },
        rows_sha256=digest(rows),
        false_accepts=[row["key"] for row, score in results if not row["gold"] and score >= cut],
    )
    report["rows"] = [
        dict(key=row["key"], gold=row["gold"], score=sc, accept=sc >= cut) for row, sc in results
    ]
    report["sources"] = dict(live=sha(live_path), model=sha(model_path))
    report["cross"] = cross(model_path, diagnostic=True, details=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("action", choices=("collect", "fit", "evaluate"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--live", type=Path, default=LIVE)
    parser.add_argument("--split", choices=SPLITS, default="blind")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.action == "collect":
        collect(args)
    elif args.action == "fit":
        fit(args.model, args.live)
    else:
        report = evaluate(args.model, args.live, args.split)
        if args.save:
            require(args.split == "blind", "only freeze the original diagnostic split")
            save(REPORT, report)
        if args.split == "blind":
            require(digest(report) == digest(read(REPORT)), "diagnostic changed")
        print(report["by_language"], report["cross"]["all"])


if __name__ == "__main__":
    main()
