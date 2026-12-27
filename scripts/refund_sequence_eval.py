"""Freeze, verify and independently collect both sides on two sequentially accessed Q8 readers."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_sequence import SequenceAgent
from scripts.refund_sequence_agreement import POLICY, check
from scripts.refund_sequence_data import BANK, SOURCE, audit, groups
from scripts.refund_sequence_fit import MODEL
from scripts.refund_sequence_replay import ARMS, LIVE, NEW, OLD, REGRESSION
from scripts.refund_sequence_services import TITLES, book, catalog
from scripts.refund_sequence_source import FOLDER, PAIRS
from scripts.refund_sequence_source import SOURCE as PAIRED
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_collect import headroom, prefix
from scripts.refund_token_agent import Tokens
from scripts.refund_token_eval import LOCK as PRIOR
from scripts.refund_token_eval import WARM
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_preview import BINDING
from scripts.refund_token_preview import verify as prior_check
from scripts.refund_token_replay import measured
from scripts.refund_token_runtime import checked_offsets, encoder
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

LOCK = FOLDER / "lock.json"
TRIAL = FOLDER / "live.json.gz"
REPORT = FOLDER / "report.json.gz"
HOST = FOLDER / "host.json.gz"
RACE = FOLDER / "race.json.gz"
SEED = 160927
DRAWS = 10000
GOALS = dict(
    bilingual=True,
    prior=True,
    prior_local=True,
    paired=True,
    wrong=0,
    unwanted=0,
    proposals=True,
    terminal=True,
    same_usage=True,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
CODES = (
    "",
    "_agreement",
    "_data",
    "_eval",
    "_external",
    "_fit",
    "_model",
    "_replay",
    "_services",
    "_source",
)
OTHERS = (
    "refund_token_preview",
    "refund_token_check",
    "refund_token_host",
    "refund_token_agent",
    "refund_token_eval",
    "refund_token_data",
    "refund_token_replay",
    "refund_token_runtime",
    "refund_components_book",
    "refund_cooperation",
    "refund_cooperation_eval",
    "refund_casework",
    "refund_span_collect",
    "refund_transfer_eval",
    "refund_transfer_check",
)


def files():
    paths = (
        PRIOR,
        BINDING,
        MODEL,
        POLICY,
        PAIRED,
        PAIRS,
        TITLES,
        REGRESSION,
        BANK,
        SOURCE,
        *(ROOT / f"docs/refund-sequence-{k}.md" for k in ("goal", "method", "intake")),
        *(ROOT / f"scripts/refund_sequence{k}.py" for k in CODES),
        *(ROOT / f"scripts/{k}.py" for k in OTHERS),
    )
    return {p.relative_to(ROOT).as_posix(): study_sha(p) for p in paths}


def inventory(base):
    from tokenizers import Tokenizer

    tok = base / "tokenizer.json"
    require(sha(tok) == FILES[tok.name][1], "wrong tokenizer")
    t = Tokenizer.from_file(str(tok))
    require(t.truncation is None and t.padding is None, "input clipping")
    lengths = {}
    hashes = {}
    for part in groups().values():
        for row in part:
            enc = t.encode(row.text)
            offsets = checked_offsets(row.text, enc.ids, enc.offsets)
            hashes[row.key] = digest([row.text, enc.ids, offsets])
            lengths[row.key] = len(enc.ids)
    return lengths, hashes


def manifest(lengths, hashes, *, full=True):
    prior_check(offline=True)
    policy = check() if full else read(POLICY)
    keys = [r.key for part in groups().values() for r in part]
    require(
        list(lengths) == list(hashes) == keys
        and len(keys) == 8424
        and all(type(n) is int and 0 < n <= 128 for n in lengths.values())
        and all(type(h) is str and len(h) == 64 for h in hashes.values()),
        "bad token inventory",
    )
    return dict(
        schema="llmguard.sequence.plan.v1",
        files=files(),
        study=audit(full=full),
        arms=list(ARMS),
        live=list(LIVE),
        selected=policy["selected"],
        warmup=WARM,
        goals=GOALS,
        seed=SEED,
        draws=DRAWS,
        lengths=lengths,
        hashes=hashes,
    )


def freeze(base):
    doc = manifest(*inventory(base))
    if not LOCK.exists():
        save(LOCK, doc)
    require(doc == read(LOCK), "existing plan differs")
    print(len(doc["lengths"]), max(doc["lengths"].values()), sha(LOCK), flush=True)


def verified(*, full=True):
    doc = read(LOCK)
    require(
        digest(doc) == digest(manifest(doc["lengths"], doc["hashes"], full=full)), "plan changed"
    )
    return doc


def agents(*, offline=False):
    return {
        OLD: Tokens(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=offline),
        NEW: SequenceAgent(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=offline),
    }


def order():
    for j, (name, rows) in enumerate(groups().items()):
        seen: dict[str, int] = {}
        for r in rows:
            i = seen.get(r.lang, 0)
            seen[r.lang] = i + 1
            for arm in LIVE if (j + i) % 2 == 0 else reversed(LIVE):
                yield name, arm, r


def warm(readers):
    import time

    for k, e in readers.items():
        ids = e.tokens(WARM)
        start = time.perf_counter()
        data = e.embed(ids)
        e.stats.update(
            warmup_ms=round((time.perf_counter() - start) * 1000, 4),
            warmup_tokens=len(ids),
            warmup_hash=digest([data.ids, data.offsets, data.last, data.body]),
            arm=k,
        )
    require(readers[OLD].stats["warmup_hash"] == readers[NEW].stats["warmup_hash"], "warmup drift")


def collect(a, plan, stamp, seq, count, run):
    headroom(2760, a.wait)
    with (
        encoder(a.cpu, a.base, a.server) as before,
        encoder(a.cpu, a.base, a.server) as after,
        a.journal.open("a", encoding="utf8") as stream,
    ):
        readers = {OLD: before, NEW: after}
        warm(readers)
        both = agents()
        current = None
        for i, (name, arm, r) in enumerate(order()):
            if i < count:
                continue
            if current != name:
                current = name
                print(i, len(seq), name, flush=True)
            key = arm + "/" + r.key
            require(seq[i] == key, "unexpected sequence")
            enc = readers[arm]
            entry = dict(key=key, plan=stamp, run=f"{run + 1}-{arm}", runtime=enc.stats)
            headroom(1120, a.wait)
            d = measured(enc, both[arm], r, plan["lengths"][r.key], stream, entry)
            if d["calls"]:
                trace = d["sequence"]
                require(
                    digest([r.text, trace["ids"], trace["offsets"]]) == plan["hashes"][r.key],
                    "different input",
                )


def measure(a):
    require(not a.output.exists(), "fresh target required")
    stamp = sha(LOCK)
    plan = verified(full=False)
    require(inventory(a.base) == (plan["lengths"], plan["hashes"]), "changed tokens")
    seq = [arm + "/" + r.key for _, arm, r in order()]
    count, run = prefix(a.journal, stamp, seq)
    if count < len(seq):
        collect(a, plan, stamp, seq, count, run)
    require(sha(LOCK) == stamp and verified(full=False) == plan, "changed runtime")
    records, failures, runs = resume(a.journal, stamp)
    require(list(records) == seq, "incomplete measurements")
    live = {arm: {k: records[arm + "/" + k] for k in plan["lengths"]} for arm in LIVE}
    compress(
        a.output,
        dict(plan=stamp, sequence=digest(seq), runs=runs, interruptions=failures, live=live),
    )
    print(len(seq), "observations", len(failures), "interruptions", sha(a.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "check", "measure"))
    p.add_argument("--journal", type=Path, default=Path("reports/sequence-live.jsonl"))
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--wait", type=int, default=240)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.base)
    elif a.action == "check":
        print(len(verified()["lengths"]))
    else:
        with exclusive(a.journal.parent):
            measure(a)
