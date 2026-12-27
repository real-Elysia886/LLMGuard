"""Lock the trial before collecting. Run isolated old and new Q8 servers, one request at a time."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_components import Components
from scripts.refund_components_eval import LOCK as PRIOR
from scripts.refund_components_eval import REPORT as EARLIER
from scripts.refund_components_preview import verify as previous
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_eval import measured as last_only
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_span_collect import headroom, prefix
from scripts.refund_token_agent import Tokens
from scripts.refund_token_collect import FOLDER
from scripts.refund_token_data import audit, groups
from scripts.refund_token_fit import MODEL, check
from scripts.refund_token_history import HISTORY, SUMMARY
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_replay import ARMS, LIVE, NEW, OLD, measured
from scripts.refund_token_runtime import checked_offsets, encoder
from scripts.refund_token_services import book, catalog
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

LOCK = FOLDER / "lock.json"
TRIAL = FOLDER / "live.json.gz"
REPORT = FOLDER / "report.json.gz"
RACE = FOLDER / "race.json.gz"
HOST = FOLDER / "host.json.gz"
SEED = 150731
DRAWS = 10000
WARM = "The hinges rusted before the first use. I would like my [sum] back on order [id] ."
GOALS = dict(
    bilingual=True,
    prior_local=True,
    wrong=0,
    unwanted=0,
    proposals=True,
    terminal=True,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
SCRIPTS = (
    "agent",
    "collect",
    "data",
    "edits",
    "eval",
    "external",
    "fit",
    "history",
    "model",
    "pipeline",
    "replay",
    "runtime",
    "scope",
    "services",
)
OTHER = (
    "refund_shift_eval",
    "refund_cooperation_check",
    "refund_cooperation_eval",
    "refund_handoff_eval",
    "refund_transfer_eval",
    "refund_transfer_check",
    "refund_casework",
    "refund_span_collect",
    "refund_components_check",
    "refund_components_host",
    "refund_components_preview",
)
ARTIFACTS = (
    "basic.json.gz",
    "polarity.json.gz",
    "context.json.gz",
    "concurrent.json.gz",
    "edits.json.gz",
    "conditions.txt",
    "edits.txt",
    "services.txt",
    "outside.json",
)


def files():
    paths = (
        PRIOR,
        EARLIER,
        MODEL,
        HISTORY,
        SUMMARY,
        *(ROOT / f"docs/refund-token-{k}.md" for k in ("method", "goal", "intake")),
        *(FOLDER / k for k in ARTIFACTS),
        *(ROOT / f"scripts/refund_token_{k}.py" for k in SCRIPTS),
        *(ROOT / f"scripts/{k}.py" for k in OTHER),
    )
    return {p.relative_to(ROOT).as_posix(): study_sha(p) for p in paths}


def inventory(base):
    from tokenizers import Tokenizer

    tok = base / "tokenizer.json"
    require(sha(tok) == FILES[tok.name][1], "wrong tokenizer")
    t = Tokenizer.from_file(str(tok))
    require(t.truncation is None and t.padding is None, "padded or truncated")
    lengths = {}
    hashes = {}
    for rows in groups().values():
        for r in rows:
            c = t.encode(r.text)
            offsets = checked_offsets(r.text, c.ids, c.offsets)
            hashes[r.key] = digest([r.text, c.ids, offsets])
            lengths[r.key] = len(c.ids)
    return lengths, hashes


def manifest(lengths, hashes, *, full=True):
    previous(offline=True)
    model = check(MODEL) if full else read(MODEL)
    keys = [r.key for rows in groups().values() for r in rows]
    require(
        len(lengths) == len(keys)
        and list(lengths) == list(hashes) == keys
        and all(type(n) is int and 0 < n <= 128 for n in lengths.values())
        and all(type(h) is str and len(h) == 64 for h in hashes.values()),
        "inventory",
    )
    return dict(
        schema="llmguard.positions.plan.v1",
        files=files(),
        study=audit(full=full),
        arms=list(ARMS),
        live=list(LIVE),
        selected=model["selected"],
        warmup=WARM,
        goals=GOALS,
        seed=SEED,
        draws=DRAWS,
        lengths=lengths,
        hashes=hashes,
    )


def freeze(base):
    data = manifest(*inventory(base))
    if not LOCK.exists():
        save(LOCK, data)
    require(digest(data) == digest(read(LOCK)), "existing lock mismatch")
    print(len(data["lengths"]), max(data["lengths"].values()), sha(LOCK), flush=True)


def verified(*, full=True):
    p = read(LOCK)
    require(digest(p) == digest(manifest(p["lengths"], p["hashes"], full=full)), "changed plan")
    return p


def agents(*, offline=False):
    return {
        OLD: Components(Origin.CUSTOMER, catalog=catalog(), book=book()),
        NEW: Tokens(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=offline),
    }


def order():
    for j, (name, rows) in enumerate(groups().items()):
        counts: dict[str, int] = {}
        for r in rows:
            i = counts.get(r.lang, 0)
            counts[r.lang] = i + 1
            for arm in LIVE if (j + i) % 2 == 0 else reversed(LIVE):
                yield name, arm, r


def warm(readers):
    values = {}
    for k, e in readers.items():
        ids = e.tokens(WARM)
        start = time.perf_counter()
        data = e.embed(ids)
        v = tuple(data) if k == OLD else data.last
        e.stats.update(
            warmup_ms=round((time.perf_counter() - start) * 1000, 4),
            warmup_tokens=len(ids),
            warmup_hash=digest(v),
            arm=k,
        )
        values[k] = (ids, v)
    require(
        values[OLD][0] == values[NEW][0]
        and max(abs(a - b) for a, b in zip(values[OLD][1], values[NEW][1], strict=True)) <= 1e-6,
        "warmup mismatch",
    )


def collect(a, plan, stamp, seq, count, run):
    headroom(3000, a.wait)
    with (
        encoder_for(a.cpu, a.base, a.server) as (old, binary),
        encoder(a.cpu, a.base, a.server) as new,
        a.journal.open("a", encoding="utf8") as stream,
    ):
        require(binary == read(BINARY)["head"], "unexpected binary")
        readers = {OLD: old, NEW: new}
        warm(readers)
        both = agents()
        current = None
        for i, (name, arm, r) in enumerate(order()):
            if i < count:
                continue
            if name != current:
                current = name
                print(i, len(seq), name, flush=True)
            key = arm + "/" + r.key
            require(seq[i] == key, "sequence drift")
            enc = readers[arm]
            entry = dict(key=key, plan=stamp, run=f"{run + 1}-{arm}", runtime=enc.stats)
            headroom(1120, a.wait)
            fn = last_only if arm == OLD else measured
            d = fn(enc, both[arm], r, plan["lengths"][r.key], stream, entry)
            if arm == NEW and d["calls"]:
                trace = d["sequence"]
                require(
                    digest([r.text, trace["ids"], trace["offsets"]]) == plan["hashes"][r.key],
                    "unexpected offsets",
                )


def measure(a):
    require(not a.output.exists(), "fresh output required")
    stamp = sha(LOCK)
    plan = verified(full=False)
    require(inventory(a.base) == (plan["lengths"], plan["hashes"]), "changed tokens")
    seq = [arm + "/" + r.key for _, arm, r in order()]
    count, run = prefix(a.journal, stamp, seq)
    if count < len(seq):
        collect(a, plan, stamp, seq, count, run)
    require(sha(LOCK) == stamp and verified(full=False) == plan, "runtime drift")
    records, failures, runs = resume(a.journal, stamp)
    require(list(records) == seq, "missing measurements")
    live = {arm: {k: records[arm + "/" + k] for k in plan["lengths"]} for arm in LIVE}
    compress(
        a.output,
        dict(plan=stamp, sequence=digest(seq), runs=runs, interruptions=failures, live=live),
    )
    print(len(seq), "measured", len(failures), "interruptions", sha(a.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "check", "measure"))
    p.add_argument("--journal", type=Path, default=Path("reports/token-live.jsonl"))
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
