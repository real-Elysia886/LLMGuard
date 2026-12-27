"""Freeze inputs and method, then interleave the two versions on a two-thread Q8 encoder."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_assist import MANIFEST, verify_runtime
from scripts.refund_contrast_agent import Scoped
from scripts.refund_contrast_eval import LOCK as PRIOR
from scripts.refund_contrast_eval import TRIAL as OLD
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_span import Spans
from scripts.refund_span_data import TOPIC, audit, catalog, groups
from scripts.refund_span_external import INITIAL, PARALLEL, SUPPORT
from scripts.refund_span_fit import MODEL, MODES, check
from scripts.refund_span_history import MORE
from scripts.refund_span_source import FOLDER, VECTORS
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

LOCK = FOLDER / "lock.json"
TRIAL = FOLDER / "live.json.gz"
REPORT = FOLDER / "report.json.gz"
RACE = FOLDER / "race.json"
HOST = FOLDER / "host.json.gz"
LIVE = ("twelfth", "thirteenth")
ARMS = ("twelfth", "host", "support", *MODES, "no_catalog", "thirteenth")
GOALS = dict(
    positive_delta=True,
    bilingual=True,
    natural=True,
    paired=True,
    retain_proposals=True,
    wrong=0,
    unwanted=0,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
SEED = 130941
DRAWS = 10000


def manifest(lengths):
    verify_runtime(offline=True)
    require(all(sha(ROOT / k) == v for k, v in read(PRIOR)["files"].items()), "prior drift")
    model = check(MODEL)
    paths = (
        MANIFEST,
        FOLDER / "README.md",
        FOLDER / "initial.json.gz",
        PRIOR,
        OLD,
        TOPIC,
        PARALLEL,
        SUPPORT,
        INITIAL,
        MODEL,
        MORE,
        VECTORS,
        ROOT / "docs/refund-span-goal.md",
        ROOT / "docs/refund-span-intake.md",
        *(
            ROOT / "scripts" / f"refund_span{x}.py"
            for x in (
                "",
                "_data",
                "_eval",
                "_external",
                "_features",
                "_fit",
                "_history",
                "_rules",
                "_source",
            )
        ),
        *(
            ROOT / "scripts" / f"refund_{x}.py"
            for x in (
                "casework",
                "handoff_host",
                "handoff_check",
                "cooperation_check",
                "history_check",
                "transfer_check",
                "resolver_check",
            )
        ),
    )
    keys = [r.key for rows in groups().values() for r in rows]
    require(
        len(keys) == len(lengths)
        and set(keys) == set(lengths)
        and all(type(n) is int and 0 < n <= 128 for n in lengths.values()),
        "token inventory",
    )
    return dict(
        schema="llmguard.span.plan.v1",
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        groups=audit(),
        catalog=digest(catalog().lines),
        goals=GOALS,
        arms=list(ARMS),
        live=list(LIVE),
        selected=model["selected"],
        seed=SEED,
        draws=DRAWS,
        lengths=lengths,
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer")
    t = Tokenizer.from_file(str(path))
    require(t.truncation is None, "truncation")
    lengths = {r.key: len(t.encode(r.text).ids) for rows in groups().values() for r in rows}
    plan = manifest(lengths)
    if LOCK.exists():
        require(digest(plan) == digest(read(LOCK)), "lock already exists")
    else:
        save(LOCK, plan)
    print(len(lengths), max(lengths.values()), sha(LOCK))


def verified():
    d = read(LOCK)
    require(digest(d) == digest(manifest(d["lengths"])), "changed plan")
    return d


def agents():
    return dict(
        thirteenth=Spans(Origin.CUSTOMER, catalog=catalog()),
        twelfth=Scoped(Origin.CUSTOMER, catalog=catalog()),
    )


def order():
    # In each group alternate the first arm within each language, then invert.
    for j, (name, rows) in enumerate(groups().items()):
        counts = {}
        for r in rows:
            i = counts.get(r.lang, 0)
            counts[r.lang] = i + 1
            for arm in LIVE if (i + j) % 2 == 0 else reversed(LIVE):
                yield name, arm, r


def measure(a):
    require(not a.output.exists(), "choose a new output")
    plan = verified()
    path = a.journal or a.output.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = sha(LOCK)
    records, interruptions, runs = resume(path, stamp)
    sequence = [arm + "/" + r.key for _, arm, r in order()]
    require(list(records) == sequence[: len(records)], "journal order")
    run = str(len(runs) + 1)
    instances = agents()
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, binary),
        path.open("a", encoding="utf8") as f,
    ):
        require(binary == read(BINARY)["head"], "deployment mismatch")
        current = None
        for name, arm, r in order():
            key = arm + "/" + r.key
            if key in records:
                continue
            if current != name:
                current = name
                print(len(records), "/", len(sequence), name, flush=True)
            entry = dict(plan=stamp, key=key, run=run, runtime=enc.stats)
            records[key] = measured(enc, instances[arm], r, plan["lengths"][r.key], f, entry)
            runs[run] = enc.stats
    require(list(records) == sequence, "coverage")
    live = {k: {i: records[k + "/" + i] for i in plan["lengths"]} for k in LIVE}
    compress(
        a.output,
        dict(
            plan=stamp, sequence=digest(sequence), runs=runs, interruptions=interruptions, live=live
        ),
    )
    print(len(records), "decisions", len(interruptions), "interruptions", sha(a.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "measure", "check"))
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--journal", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.base)
    elif a.action == "measure":
        measure(a)
    else:
        print(verified()["groups"])
