"""Collect the frozen training/development predicates. No trial message enters this job."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from scripts import refund_components_context as third
from scripts import refund_components_polarity as second
from scripts import refund_components_source as first
from scripts import refund_token_runtime as rt
from scripts.qwen_base import sha
from scripts.refund_exclusive import exclusive
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_collect import headroom, prefix
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_eval import resume

FOLDER = DATA / "token"
SOURCES = {"basic": first, "polarity": second, "context": third}
MAX_DELTA = 1e-6


@dataclass(frozen=True)
class Example:
    split: str
    row: Case
    title: str
    subject: str
    tail: str
    unrelated: tuple = ()

    @property
    def span(self):
        text = self.row.text.lower()
        target = self.subject + ("" if self.row.lang == "zh" else " ") + self.tail
        target = target.lower()
        require(
            text.count(target) == 1 and len(text) == len(self.row.text), "unlocated " + self.row.key
        )
        end = text.index(target) + len(target)
        return end - len(self.tail), end

    def summary(self):
        return [
            self.split,
            vars(self.row),
            self.title,
            self.subject,
            self.tail,
            self.span,
            self.unrelated,
        ]


def material(name):
    m = SOURCES[name]
    return [Example(*x[:5]) for x in m.pieces()], m.VECTORS


def manifest(name, rows, old, source, *, historical=True):
    require(rows and len({x.row.key for x in rows}) == len(rows), "duplicate training key")
    identify = study_sha if historical else sha
    return dict(
        name=name,
        code=identify(Path(__file__)),
        runtime=identify(Path(rt.__file__)),
        source=identify(source) if source else None,
        reference=sha(old) if old else None,
        samples=digest([x.summary() for x in rows]),
    )


def validate(rec, text, bounds):
    ev = rec["evidence"]
    ids = ev["ids"]
    offsets = rt.checked_offsets(text, ids, [tuple(x) for x in ev["offsets"]])
    positions = rt.span_ids(offsets, *bounds)
    require(
        rec["tokens"] == len(ids)
        and tuple(ev["span"]) == bounds
        and positions == tuple(ev["index"])
        and len(positions) == len(ev["hidden"]),
        "bad alignment",
    )
    v = rt.decode(rec["vector"])
    require(ev["binding"] == digest([text, ids, offsets, *bounds, v]), "detached terminal")
    return v, [rt.decode(s, rt.HALF) for s in ev["hidden"]]


def gap(rec, ref, vector):
    require(rec["tokens"] == ref["tokens"], "changed tokenizer length")
    return max(abs(a - b) for a, b in zip(vector, rt.decode(ref["vector"]), strict=True))


def check(meta, rows, old, path):
    data = unpack(path, 160 * 1024**2)
    require(
        data["meta"] == meta
        and data["runs"]
        and list(data["records"]) == [x.row.key for x in rows],
        "source drift",
    )
    for stats in data["runs"].values():
        runtime(stats)
        require(stats["pooling"] == "none" and stats["batch_threads"] == 2, "wrong reader")
    for x in data["interruptions"]:
        require(
            x["plan"] == digest(meta) and x["key"] in data["records"] and x["interrupted"],
            "bad failure",
        )
    baseline = unpack(old)["records"] if old else None
    maximum = 0
    count = 0
    for ex in rows:
        rec = data["records"][ex.row.key]
        v, hidden = validate(rec, ex.row.text, ex.span)
        count += len(hidden)
        if baseline:
            delta = gap(rec, baseline[ex.row.key], v)
            require(delta == rec["max_delta"] and delta <= MAX_DELTA, "terminal drift")
            maximum = max(maximum, delta)
    print(path, len(rows), count, maximum, len(data["interruptions"]), sha(path), flush=True)
    return data["records"]


def collect(a, meta, rows, old, path, journal):
    # This boundary is also used by direct collector, edits and paired-data CLIs.
    with exclusive(journal.parent):
        _collect(a, meta, rows, old, path, journal)


def _collect(a, meta, rows, old, path, journal):
    require(not path.exists(), "choose a new archive")
    path.parent.mkdir(exist_ok=True, parents=True)
    journal.parent.mkdir(exist_ok=True, parents=True)
    stamp = digest(meta)
    seq = [x.row.key for x in rows]
    n, run = prefix(journal, stamp, seq)
    if getattr(a, "recover", False):
        require(n == len(seq), "never append current reads to a recovered study")
    if n < len(seq):
        headroom(2024, a.wait)
        refs = unpack(old)["records"] if old else None
        with rt.encoder(a.cpu, a.base, a.server) as enc, journal.open("a", encoding="utf8") as f:
            for i, ex in enumerate(rows[n:], n + 1):
                headroom(1120, a.wait)
                r = ex.row
                entry = dict(plan=stamp, key=r.key, run=str(run + 1), runtime=enc.stats)
                try:
                    t = time.perf_counter()
                    ids = enc.tokens(r.text)
                    read = enc.embed(ids)
                    rec = dict(
                        tokens=len(ids),
                        vector=rt.pack(read.last),
                        evidence=read.evidence(*ex.span),
                        ms=round(1000 * (time.perf_counter() - t), 4),
                    )
                    if refs:
                        rec["max_delta"] = gap(rec, refs[r.key], read.last)
                except Exception as e:
                    print(json.dumps(dict(entry, interrupted=type(e).__name__)), file=f, flush=True)
                    raise
                print(json.dumps(dict(entry, record=rec), allow_nan=False), file=f, flush=True)
                if i % 200 == 0:
                    print(
                        meta["name"], i, len(rows), enc.stats["minimum_available_mib"], flush=True
                    )
        del enc, refs
    records, interruptions, runs = resume(journal, stamp)
    require(list(records) == seq, "incomplete collection")
    compress(path, dict(meta=meta, records=records, runs=runs, interruptions=interruptions))


def job(a, name, rows, old=None, source=None):
    path = a.folder / (name + ".json.gz")
    original = (
        path.resolve()
        == (DATA / ("sequence" if name == "paired" else "token") / path.name).resolve()
    )
    recovered = bool(getattr(a, "recover", False))
    meta = manifest(name, rows, old, source, historical=(original and path.exists()) or recovered)
    if a.collect and not path.exists():
        collect(a, meta, rows, old, path, a.journals / ("tokens-" + name + ".jsonl"))
    return check(meta, rows, old, path)


def settings(p):
    arguments(p)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--journals", type=Path, default=Path("reports"))
    p.add_argument("--wait", type=int, default=120)
    p.add_argument("--collect", action="store_true")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--source", choices=SOURCES)
    a = p.parse_args()
    for k in [a.source] if a.source else SOURCES:
        job(a, k, *material(k))
