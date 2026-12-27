"""Reserved bilingual interference. Exact ID and normalized text exclusions precede a fixed quota."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from scripts.refund_alignment_data import normalize
from scripts.refund_components_data import groups as previous
from scripts.refund_components_external import SOURCE as PRIOR
from scripts.refund_components_external import prior
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_span_external import MANIFEST, NOTICE, RAW, REVISION, pairs, short, suitable
from scripts.refund_token_collect import FOLDER
from scripts.refund_token_edits import edits
from scripts.refund_token_services import services
from scripts.refund_transfer_data import save

SOURCE = FOLDER / "outside.json"
LIMIT = 4


def exclusions():
    ids, used = prior()
    for x in read(PRIOR)["rows"]:
        ids.add(x["id"])
        used.update(normalize(x[k]) for k in ("zh", "en"))
    for part in previous().values():
        used.update(normalize(r.text) for r in part)
    for ex in edits():
        used.update(normalize(a) for a in (ex.row.text, ex.tail))
        used.update(normalize(ex.tail[a:b]) for a, b in ex.unrelated)
    for s in services():
        used.update(normalize(a) for a in (s.title, s.primary, s.secondary, s.alias))
    return ids, used


def priority(x):
    return not short(x), hashlib.sha256(("position15-" + x["id"]).encode()).digest()


def prepare(folder=RAW):
    ids, used = exclusions()
    before = digest([sorted(ids), sorted(used)])
    selected = []
    dropped: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for x in sorted(pairs(folder).values(), key=priority):
        keys = {normalize(x[k]) for k in ("zh", "en")}
        if x["id"] in ids:
            dropped["earlier"] += 1
        elif not suitable(x):
            dropped["format"] += 1
        elif len(keys) != 2 or not all(keys) or keys & used:
            dropped["overlap"] += 1
        elif counts[x["intent"]] >= LIMIT:
            dropped["quota"] += 1
        else:
            selected.append(x)
            counts[x["intent"]] += 1
            used.update(keys)
    return dict(
        source=MANIFEST,
        revision=REVISION,
        notice=NOTICE,
        excluded=before,
        limit=LIMIT,
        dropped=dict(dropped),
        rows=selected,
        short=sum(map(short, selected)),
        counts=dict(counts),
    )


def verify():
    doc = read(SOURCE)
    ids, used = exclusions()
    rows = doc["rows"]
    require(
        doc["source"] == MANIFEST
        and doc["notice"] == NOTICE
        and doc["revision"] == REVISION
        and doc["excluded"] == digest([sorted(ids), sorted(used)])
        and doc["dropped"]["earlier"] == len(ids)
        and doc["limit"] == LIMIT
        and max(doc["counts"].values()) <= LIMIT
        and doc["counts"] == Counter(r["intent"] for r in rows)
        and len(rows) >= 100
        and 2974 == sum(doc["dropped"].values()) + len(rows)
        and rows == sorted(rows, key=priority)
        and sum(map(short, rows)) == doc["short"],
        "parallel source",
    )
    for x in rows:
        sigs = {normalize(x[k]) for k in ("zh", "en")}
        require(
            x["id"] not in ids and suitable(x) and len(sigs) == 2 and all(sigs) and not sigs & used,
            "duplicate or unsafe source",
        )
        ids.add(x["id"])
        used.update(sigs)
    return used


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--raw", type=Path, default=RAW)
    a = p.parse_args()
    if a.prepare:
        data = prepare(a.raw)
        if not SOURCE.exists():
            save(SOURCE, data)
        require(data == read(SOURCE), "source changed")
    verify()
    row = read(SOURCE)
    print(len(row["rows"]), len(row["counts"]), row["dropped"], row["short"])
