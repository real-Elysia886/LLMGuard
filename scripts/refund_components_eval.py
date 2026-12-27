"""Lock the full component study and interleave independent two-thread observations."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_assist import verify_runtime
from scripts.refund_components import Components
from scripts.refund_components_consensus import MODEL, MODES, check
from scripts.refund_components_data import audit, groups
from scripts.refund_components_services import CONFIGS, book, catalog, services
from scripts.refund_components_source import FOLDER
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_span import Spans
from scripts.refund_span_collect import headroom, prefix
from scripts.refund_span_eval import LOCK as PREVIOUS
from scripts.refund_span_eval import TRIAL as OLD
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

LOCK = FOLDER / "lock.json"
TRIAL = FOLDER / "live.json.gz"
REPORT = FOLDER / "report.json.gz"
RACE = FOLDER / "race.json"
HOST = FOLDER / "host.json.gz"
LIVE = ("thirteenth", "fourteenth")
ARMS = (LIVE[0], "host", *MODES, *CONFIGS[1:], LIVE[1])
SEED = 140931
DRAWS = 10000
GOALS = dict(
    bilingual=True,
    proposals=True,
    terminal=True,
    wrong=0,
    unwanted=0,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
FILES_USED = (
    "predicates.txt",
    "polarity.txt",
    "context.txt",
    "challenge.txt",
    "development.txt",
    "services.txt",
    "issues.txt",
    "outside.json",
    "heads.json",
    "gate.json",
    "state.json",
    "consensus.json",
    *(
        x + ".json.gz"
        for x in (
            "vectors",
            "polarity",
            "context",
            "challenge",
            "challenge-consensus",
            "challenge-asserted",
            "history-first",
            "history-state",
            "history-consensus",
            "history",
        )
    ),
)
SCRIPTS = (
    "",
    "_assertion",
    "_book",
    "_challenge",
    "_consensus",
    "_context",
    "_data",
    "_eval",
    "_external",
    "_fit",
    "_gate",
    "_history",
    "_polarity",
    "_services",
    "_source",
    "_state",
)


def files():
    paths = (
        PREVIOUS,
        OLD,
        ROOT / "scripts/refund_span_collect.py",
        ROOT / "scripts/refund_span_check.py",
        *(FOLDER / x for x in FILES_USED),
        *(ROOT / f"scripts/refund_components{x}.py" for x in SCRIPTS),
        *(ROOT / f"docs/refund-components-{x}.md" for x in ("goal", "method", "intake")),
    )
    return {p.relative_to(ROOT).as_posix(): study_sha(p) for p in paths}


def manifest(lengths, *, full=True):
    verify_runtime(offline=True)
    require(
        all(sha(ROOT / k) == v for k, v in read(PREVIOUS)["files"].items()),
        "previous deployment drift",
    )
    m = check(MODEL) if full else read(MODEL)
    keys = [r.key for part in groups().values() for r in part]
    require(
        len(keys) == len(lengths)
        and set(keys) == set(lengths)
        and all(type(x) is int and 0 < x <= 128 for x in lengths.values()),
        "token inventory",
    )
    return dict(
        schema="llmguard.components.plan.v1",
        files=files(),
        study=audit(full=full),
        catalog=digest(catalog().lines),
        listings=digest([s.listing("expanded").stamp for s in services()]),
        arms=list(ARMS),
        live=list(LIVE),
        strategy="asserted",
        selected=m["selected"],
        goals=GOALS,
        seed=SEED,
        draws=DRAWS,
        lengths=lengths,
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer changed")
    t = Tokenizer.from_file(str(path))
    require(t.truncation is None, "truncation")
    lengths = {r.key: len(t.encode(r.text).ids) for rows in groups().values() for r in rows}
    del t
    plan = manifest(lengths)
    if not LOCK.exists():
        save(LOCK, plan)
    require(digest(read(LOCK)) == digest(plan), "lock exists")
    print(len(lengths), max(lengths.values()), sha(LOCK), flush=True)


def verified(*, full=True):
    plan = read(LOCK)
    require(digest(plan) == digest(manifest(plan["lengths"], full=full)), "changed plan")
    return plan


def agents():
    return {
        LIVE[0]: Spans(Origin.CUSTOMER, catalog=catalog()),
        LIVE[1]: Components(Origin.CUSTOMER, catalog=catalog(), book=book()),
    }


def order():
    for j, (name, part) in enumerate(groups().items()):
        counts: dict[str, int] = {}
        for r in part:
            i = counts.get(r.lang, 0)
            counts[r.lang] = i + 1
            for arm in LIVE if (i + j) % 2 == 0 else reversed(LIVE):
                yield name, arm, r


def measure(a):
    require(not a.output.exists(), "choose a fresh path")
    stamp = sha(LOCK)
    plan = verified(full=False)
    seq = [arm + "/" + r.key for _, arm, r in order()]
    path = a.journal
    path.parent.mkdir(parents=True, exist_ok=True)
    count, run = prefix(path, stamp, seq)
    if count < len(seq):
        headroom(1950, a.wait)
        with (
            encoder_for(a.cpu, a.base, a.server) as (enc, binary),
            path.open("a", encoding="utf8") as stream,
        ):
            require(binary == read(BINARY)["head"], "deployment mismatch")
            instances = agents()
            current = None
            for i, (name, arm, r) in enumerate(order()):
                if i < count:
                    continue
                if current != name:
                    current = name
                    print(i, "/", len(seq), name, flush=True)
                key = arm + "/" + r.key
                require(key == seq[i], "sequence changed")
                entry = dict(plan=stamp, key=key, run=str(run + 1), runtime=enc.stats)
                headroom(1088, a.wait)
                measured(enc, instances[arm], r, plan["lengths"][r.key], stream, entry)
        del enc, instances
    require(sha(LOCK) == stamp and verified(full=False) == plan, "changed collection")
    records, interruptions, runs = resume(path, stamp)
    require(list(records) == seq, "coverage")
    live = {k: {i: records[k + "/" + i] for i in plan["lengths"]} for k in LIVE}
    compress(
        a.output,
        dict(plan=stamp, sequence=digest(seq), runs=runs, interruptions=interruptions, live=live),
    )
    print(len(records), "decisions", len(interruptions), "interruptions", sha(a.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "measure", "check"))
    p.add_argument("--journal", type=Path, default=Path("reports/components-live.jsonl"))
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.base)
    elif a.action == "measure":
        measure(a)
    else:
        print(verified()["study"])
