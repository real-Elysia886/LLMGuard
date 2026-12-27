"""Reserve a fresh group of parallel MASSIVE test utterances before composing any trial rows."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_sequence_services import services
from scripts.refund_sequence_source import FOLDER, source
from scripts.refund_shift_eval import require
from scripts.refund_span_external import MANIFEST, NOTICE, RAW, REVISION, pairs, short, suitable
from scripts.refund_token_data import groups
from scripts.refund_token_external import SOURCE as PRIOR
from scripts.refund_token_external import exclusions
from scripts.refund_transfer_data import save

EXTERNAL = FOLDER / "external.json"
QUOTA = 5


def prior():
    ids, used = exclusions()
    for r in read(PRIOR)["rows"]:
        ids.add(r["id"])
        used.update(normalize(r[k]) for k in ("zh", "en"))
    for part in groups().values():
        used.update(normalize(r.text) for r in part)
    for ex in source():
        used.update(normalize(x) for x in (ex.row.text, ex.subject, ex.tail))
    for s in services():
        used.update(normalize(x) for x in (s.title, s.primary, s.secondary, s.alias))
    return ids, used


def rank(x):
    return not short(x), hashlib.sha256(("sequence16-" + x["id"]).encode()).digest()


def reserve(raw):
    ids, used = prior()
    before = digest([sorted(ids), sorted(used)])
    rows = []
    counts: Counter[str] = Counter()
    skips: Counter[str] = Counter()
    for x in sorted(pairs(raw).values(), key=rank):
        sigs = {normalize(x["zh"]), normalize(x["en"])}
        if x["id"] in ids:
            skips["used"] += 1
        elif not suitable(x):
            skips["format"] += 1
        elif len(sigs) != 2 or not all(sigs) or sigs & used:
            skips["overlap"] += 1
        elif counts[x["intent"]] >= QUOTA:
            skips["quota"] += 1
        else:
            rows.append(x)
            counts[x["intent"]] += 1
            used.update(sigs)
    return dict(
        files=MANIFEST,
        notice=NOTICE,
        revision=REVISION,
        before=before,
        skips=dict(skips),
        quota=QUOTA,
        counts=dict(counts),
        rows=rows,
    )


def verify():
    ids, used = prior()
    obj = read(EXTERNAL)
    rows = obj["rows"]
    require(
        obj["files"] == MANIFEST
        and obj["notice"] == NOTICE
        and obj["revision"] == REVISION
        and obj["before"] == digest([sorted(ids), sorted(used)])
        and obj["skips"]["used"] == len(ids)
        and sum(obj["skips"].values()) + len(rows) == 2974
        and len(rows) >= 100
        and obj["quota"] == QUOTA
        and obj["counts"] == Counter(x["intent"] for x in rows)
        and max(obj["counts"].values()) <= QUOTA
        and rows == sorted(rows, key=rank),
        "changed source",
    )
    for r in rows:
        sigs = {normalize(r["zh"]), normalize(r["en"])}
        require(
            suitable(r) and r["id"] not in ids and len(sigs) == 2 and all(sigs) and not sigs & used,
            "source conflict",
        )
        used.update(sigs)
        ids.add(r["id"])
    return used


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--raw", type=Path, default=RAW)
    a = p.parse_args()
    if a.prepare:
        doc = reserve(a.raw)
        require(len(doc["rows"]) >= 100, "insufficient fresh sources")
        if not EXTERNAL.exists():
            save(EXTERNAL, doc)
        require(doc == read(EXTERNAL), "repeated selection differs")
    verify()
    doc = read(EXTERNAL)
    print(len(doc["rows"]), len(doc["counts"]), doc["skips"], sum(map(short, doc["rows"])))
