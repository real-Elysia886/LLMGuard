"""New aligned MASSIVE IDs for request interference and false association with valid parts."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from scripts.refund_alignment_data import normalize
from scripts.refund_components_challenge import first, other, samples, second
from scripts.refund_components_source import FOLDER
from scripts.refund_eval import read
from scripts.refund_shift_eval import require
from scripts.refund_span_data import groups as earlier
from scripts.refund_span_external import (
    MANIFEST,
    NOTICE,
    PARALLEL,
    RAW,
    REVISION,
    consumed,
    pairs,
    short,
    suitable,
)
from scripts.refund_span_external import verify as verified
from scripts.refund_transfer_data import save

SOURCE = FOLDER / "outside.json"
LIMIT = 4


def prior():
    ids, _, _, _ = consumed()
    ids.update(r["id"] for r in read(PARALLEL)["rows"])
    used = verified()
    for part in (earlier(), first()[0], second()[0], other()[0], samples()[0]):
        for rows in part.values():
            used.update(normalize(r.text) for r in rows)
    return ids, used


def priority(row):
    return not short(row), hashlib.sha256(("part14-" + row["id"]).encode()).hexdigest()


def prepare(folder=RAW):
    ids, used = prior()
    entries = pairs(folder)
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    rows = []
    for r in sorted(entries.values(), key=priority):
        sigs = {normalize(r[k]) for k in ("zh", "en")}
        if r["id"] in ids:
            skipped["earlier"] += 1
        elif not suitable(r):
            skipped["format"] += 1
        elif len(sigs) != 2 or not all(sigs) or used & sigs:
            skipped["overlap"] += 1
        elif counts[r["intent"]] >= LIMIT:
            skipped["quota"] += 1
        else:
            rows.append(r)
            counts[r["intent"]] += 1
            used.update(sigs)
    return dict(
        notice=NOTICE,
        revision=REVISION,
        source=MANIFEST,
        rows=rows,
        counts=dict(counts),
        short=sum(map(short, rows)),
        skipped=dict(skipped),
    )


def verify():
    ids, used = prior()
    data = read(SOURCE)
    rows = data["rows"]
    require(
        data["source"] == MANIFEST
        and data["notice"] == NOTICE
        and data["revision"] == REVISION
        and rows == sorted(rows, key=priority)
        and len(rows) >= 100
        and sum(data["skipped"].values()) + len(rows) == 2974
        and data["skipped"]["earlier"] == len(ids)
        and data["short"] == sum(map(short, rows))
        and max(data["counts"].values()) <= LIMIT
        and Counter(r["intent"] for r in rows) == data["counts"],
        "external provenance",
    )
    for r in rows:
        sigs = {normalize(r[k]) for k in ("zh", "en")}
        require(
            r["id"] not in ids and suitable(r) and len(sigs) == 2 and all(sigs) and not used & sigs,
            "reused source",
        )
        used.update(sigs)
        ids.add(r["id"])
    return used


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    if a.prepare:
        d = prepare(a.raw)
        if not SOURCE.exists():
            save(SOURCE, d)
        require(read(SOURCE) == d, "selection changed")
    verify()
    doc = read(SOURCE)
    print(len(doc["rows"]), len(doc["counts"]), doc["skipped"], doc["short"])
