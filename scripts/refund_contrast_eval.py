"""Freeze model, opponents and test inputs before collecting alternating two-thread runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_assist import MANIFEST, verify_runtime
from scripts.refund_contrast_agent import Scoped
from scripts.refund_contrast_data import TOPIC, audit, catalog, groups
from scripts.refund_contrast_external import SLICE
from scripts.refund_contrast_fit import FIRST, MODEL, MODES
from scripts.refund_contrast_gate import GATE, verify
from scripts.refund_contrast_length import LENGTHS, MORE
from scripts.refund_contrast_lexicon import ROLES, TABLE
from scripts.refund_contrast_source import FOLDER, VECTORS
from scripts.refund_eval import read
from scripts.refund_grounding import Grounded
from scripts.refund_grounding_eval import LOCK as PRIOR
from scripts.refund_grounding_eval import TRIAL as OLD
from scripts.refund_handoff import Origin
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_reconsider_eval import TRIAL as TENTH
from scripts.refund_resolver_eval import TRIAL as NINTH
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

LOCK = FOLDER / "lock.json"
TRIAL = FOLDER / "live.json.gz"
REPORT = FOLDER / "report.json.gz"
RACE = FOLDER / "race.json"
HOST = FOLDER / "host.json.gz"
LIVE = ("eleventh", "twelfth")
ARMS = (
    "eleventh",
    "all",
    "scope_only",
    "agreement_only",
    "unstratified",
    "without_table",
    "no_catalog",
    "balanced",
    *MODES,
    "twelfth",
)
GOALS = dict(
    positive_delta=True,
    bilingual=True,
    paired=True,
    retain_proposals=True,
    wrong=0,
    unwanted=0,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
SEED = 120763
DRAWS = 10000


def manifest(lengths):
    verify_runtime(offline=True)
    require(all(sha(ROOT / k) == v for k, v in read(PRIOR)["files"].items()), "prior drift")
    model = verify()
    paths = (
        MANIFEST,
        FOLDER / "README.md",
        PRIOR,
        OLD,
        TOPIC,
        SLICE,
        MODEL,
        FIRST,
        GATE,
        ROLES,
        TABLE,
        LENGTHS,
        MORE,
        VECTORS,
        NINTH,
        TENTH,
        ROOT / "docs/refund-contrast-goal.md",
        ROOT / "docs/refund-contrast-revision.md",
        *(
            ROOT / "scripts" / f"refund_contrast{x}.py"
            for x in (
                "",
                "_features",
                "_length",
                "_source",
                "_fit",
                "_gate",
                "_agent",
                "_history",
                "_lexicon",
                "_scope",
                "_external",
                "_data",
                "_eval",
            )
        ),
        *(
            ROOT / "scripts" / f"refund_{x}.py"
            for x in (
                "grounding_check",
                "grounding_host",
                "cooperation_eval",
                "handoff_eval",
                "transfer_eval",
                "shift_fit",
                "q8",
                "shift_eval",
                "shift_data",
                "shift_host",
                "deploy",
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
        schema="llmguard.contrast.plan.v1",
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
        eleventh=Grounded(Origin.CUSTOMER, catalog=catalog()),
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
