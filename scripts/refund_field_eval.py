"""Freeze both folds before reading Q8. Verify the same evidence from a clean offline checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_deploy import FROZEN
from scripts.refund_dual import DualAgent
from scripts.refund_eval import read
from scripts.refund_field import encoding, run_ticket
from scripts.refund_field_cases import BANK20, FOLDS, build
from scripts.refund_field_score import score, summarize
from scripts.refund_focus_eval import sources
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER, ROOT, field_sha
from scripts.refund_q8 import arguments
from scripts.refund_sequence_eval import files
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_supervised import SupervisedAgent
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

LOCK = FOLDER / "field-lock.json.gz"
DEFAULT = {s: FOLDER / f"field-{s}.json.gz" for s in FOLDS}
SCHEMA = "llmguard.field.v1"
LIMIT = 160 * 1024**2


INPUTS = FOLDER / "field-inputs.txt"


def paths(fingerprint=sha):
    """Pin exact checkout bytes, including imported readers and inherited resources."""
    names = INPUTS.read_text(encoding="utf8").splitlines()
    require(names == sorted(set(names)), "unstable dependency inventory")
    pinned = {ROOT / k for k in (*files(), *sources("fresh"))}
    pinned.update((BANK20, INPUTS, ROOT / "docs/refund-field-plan.md", ROOT / FROZEN))
    for name in names:
        p = ROOT / name
        require(
            p.is_file()
            and p.resolve().is_relative_to(ROOT)
            and p.resolve().relative_to(ROOT).as_posix() == name,
            "missing input " + name,
        )
        pinned.add(p)
    return {
        p.relative_to(ROOT).as_posix(): fingerprint(p) for p in sorted(pinned, key=Path.as_posix)
    }


def freeze(base, target):
    from tokenizers import Tokenizer

    file = base / "tokenizer.json"
    require(
        not target.exists() and sha(file) == FILES[file.name][1],
        "new lock and original tokenizer required",
    )
    tok = Tokenizer.from_file(str(file))
    require(tok.padding is tok.truncation is None, "tokenizer changes")
    rows = {}
    for fold, (_, items) in build().items():
        for item in items.values():
            row = Case(**item["row"])
            code = tok.encode(row.text)
            item.update(
                encoded=[code.ids, code.offsets], binding=digest([row.text, code.ids, code.offsets])
            )
            encoding(row, item)
        rows[fold] = items
    doc = dict(
        schema=SCHEMA,
        checkout=True,
        files=paths(),
        model=read(FROZEN)["build"]["gguf"],
        tokenizer=sha(file),
        folds=rows,
    )
    compress(target, doc)
    require(digest(unpack(target)) == digest(doc), "lock serialization")
    print(sha(target), {s: len(r) for s, r in rows.items()})


def check_revisions(expected: dict[str, str], current: dict[str, str]) -> bool:
    """A training generator fix followed the frozen inference run. Audit both sources."""
    if expected == current:
        return True
    repairs = unpack(FOLDER / "field-maintenance.json.gz")
    changed = {
        "scripts/refund_sequence_source.py",
        "scripts/refund_field_eval.py",
        "evidence/repair/lineage.json",
    }
    require(
        expected.keys() == current.keys()
        and set(repairs) == changed == {k for k in expected if expected[k] != current[k]},
        "other study input changed",
    )
    for name, pair in repairs.items():
        require(
            hashlib.sha256(pair["original"].encode("utf8")).hexdigest() == expected[name]
            and current[name] == pair["maintained"],
            "changed study revision " + name,
        )
    return True


def verified():
    doc = unpack(LOCK)
    require(
        doc["schema"] == SCHEMA
        and (
            doc["files"] == paths()
            if doc.get("checkout") is True
            else check_revisions(doc["files"], paths(field_sha))
        )
        and doc["model"] == read(FROZEN)["build"]["gguf"]
        and doc["tokenizer"] == FILES["tokenizer.json"][1]
        and doc["folds"].keys() == FOLDS.keys(),
        "study lock drift",
    )
    suites = build()
    for fold, (_, items) in suites.items():
        records = doc["folds"][fold]
        require(list(records) == list(items), "order changed")
        for key, item in items.items():
            row = Case(**item["row"])
            entry = records[key]
            encoding(row, entry)
            require(
                dict(item, encoded=entry["encoded"], binding=entry["binding"]) == entry,
                "field case changed",
            )
    return {k: (suites[k][0], v) for k, v in doc["folds"].items()}


def run(fold, suite, *, reader=None, saved=None):
    inv, items = suite
    live = reader is not None
    require(live != (saved is not None), "one source required")
    if not live:
        require(list(saved) == list(items), "incomplete trial")
    dual = DualAgent(Origin.CUSTOMER, catalog=inv.catalog(), book=inv.book(), offline=True)
    agent = SupervisedAgent(
        Origin.CUSTOMER, catalog=inv.catalog(), book=inv.book(), offline=not live
    )
    results = {}
    traces = {}
    timings = {}
    for i, (key, item) in enumerate(items.items(), 1):
        r = Case(**item["row"])
        code = encoding(r, item)
        start = time.perf_counter_ns()
        d = run_ticket(agent, r, code, reader=reader, record=None if live else saved[key])
        timings[key] = time.perf_counter_ns() - start
        if not live:
            require(digest(d) == digest(saved[key]), "offline trace drift " + key)
        old = run_ticket(dual, r, code, record=d)
        require(old.get("position_binding") == d.get("position_binding"), "changed read")
        results[key] = summarize(item, old, d)
        traces[key] = d
        if live and i % 100 == 0:
            print(fold, i, len(items), flush=True)
    return traces, score(results), timings


def validate(fold, doc, suite):
    runtime(doc["runtime"])
    require(
        doc["schema"] == SCHEMA
        and doc["fold"] == fold
        and doc["lock"] == sha(LOCK)
        and doc["runtime"]["batch_threads"] == 2
        and doc["runtime"]["pooling"] == "none"
        and list(doc["duration_ns"]) == list(suite[1])
        and all(type(n) is int and n > 0 for n in doc["duration_ns"].values()),
        "invalid trial",
    )
    records, report, _ = run(fold, suite, saved=doc["records"])
    require(
        digest(records) == digest(doc["records"]) and digest(report) == digest(doc["report"]),
        "paired results changed",
    )
    return report


def brief(fold, report):
    overall = report["metrics"]["all"]
    print(
        fold,
        json.dumps(
            dict(
                dual=overall["dual"],
                screened=overall["screened"],
                interval=overall["paired"]["interval"],
                missing=report["insufficient"],
                failed=report["failed"],
                passes=report["passes"],
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument(
        "action", choices=("freeze", "measure", "check"), nargs="?", default="check"
    )
    parser.add_argument("--fold", choices=tuple(FOLDS))
    parser.add_argument("--output", type=Path, help="unused destination, or existing check input")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.base, args.output or LOCK)
        return
    require(args.fold or (args.action == "check" and not args.output), "choose one fold")
    suites = verified()
    for fold, suite in suites.items():
        if args.fold and args.fold != fold:
            continue
        path = args.output or DEFAULT[fold]
        if args.action == "measure":
            require(not path.exists(), "choose a new output")
            if fold == "hold":
                require(
                    DEFAULT["dev"].is_file() and unpack(DEFAULT["dev"], LIMIT)["lock"] == sha(LOCK),
                    "developer fold must precede holdout",
                )
                validate("dev", unpack(DEFAULT["dev"], LIMIT), suites["dev"])
            with encoder(args.cpu, args.base, args.server) as reader:
                rows, result, timings = run(fold, suite, reader=reader)
            doc = dict(
                schema=SCHEMA,
                fold=fold,
                lock=sha(LOCK),
                records=rows,
                report=result,
                duration_ns=timings,
                runtime=reader.stats,
            )
            compress(path, doc)
            require(digest(doc) == digest(unpack(path, LIMIT)), "storage drift")
            if path.resolve() != DEFAULT[fold].resolve() and DEFAULT[fold].exists():
                require(
                    digest(rows) == digest(unpack(DEFAULT[fold], LIMIT)["records"]),
                    "decision drift",
                )
        brief(fold, validate(fold, unpack(path, LIMIT), suite))


if __name__ == "__main__":
    main()
