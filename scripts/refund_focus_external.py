"""Select unused aligned commands from local, hash-checked MASSIVE test partitions."""

from __future__ import annotations

import hashlib
from collections import Counter

from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_sequence_data import groups
from scripts.refund_sequence_external import EXTERNAL, prior
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_eval import require
from scripts.refund_span_external import MANIFEST, NOTICE, REVISION, pairs, short, suitable
from scripts.refund_transfer_data import save

TARGET = FOLDER / "focus-external.json"


def collect():
    used, seen = prior()
    for row in read(EXTERNAL)["rows"]:
        used.add(row["id"])
        seen.update(normalize(row[k]) for k in ("zh", "en"))
    seen.update(normalize(r.text) for group in groups().values() for r in group)
    before = digest([sorted(used), sorted(seen)])
    counts: Counter[str] = Counter()
    rows = []
    for row in sorted(
        pairs().values(),
        key=lambda x: (not short(x), hashlib.sha256(("focus18-" + x["id"]).encode()).digest()),
    ):
        sigs = {normalize(row[k]) for k in ("zh", "en")}
        if (
            row["id"] in used
            or len(sigs) != 2
            or not all(sigs)
            or seen & sigs
            or not suitable(row)
            or counts[row["intent"]] >= 6
        ):
            continue
        rows.append(row)
        seen.update(sigs)
        counts[row["intent"]] += 1
        if len(rows) == 120:
            break
    require(len(rows) >= 60, "external inventory")
    return dict(
        files=MANIFEST,
        notice=NOTICE,
        revision=REVISION,
        before=before,
        excluded=len(used),
        counts=dict(counts),
        rows=rows,
    )


if __name__ == "__main__":
    doc = collect()
    if not TARGET.exists():
        save(TARGET, doc)
    require(doc == read(TARGET), "external drift")
    print(doc["excluded"], len(doc["counts"]), len(doc["rows"]), digest(doc), flush=True)
