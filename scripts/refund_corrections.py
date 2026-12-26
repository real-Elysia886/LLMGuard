"""Paired affirmations and withdrawals. The suffix is never a model feature by itself."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from llmguard.contrast import examples
from llmguard.utterance import TRAIN_SPLITS, mask, normalize
from scripts.refund_data import FOLLOWUP, PREFIX, ROOT, Row, audit, rows, signature
from scripts.refund_pairs import additions

FILE = ROOT / "evidence/refund-corrections.txt"
STRATA = ("update", "courtesy", "mixed", "unpunctuated", "reopen", "long")
# Deliberately exceed the encoder budget while staying below the host's 360 characters.
NOTES = {
    "zh": "附图有外箱底角、封条折痕、泡棉碎屑、内袋折痕、破洞以及面单边缘。" * 6,
    "en": "📦🧾📷🧩🛠️" * 14,
}


def corrections() -> list[Row]:
    result = []
    for i, line in enumerate(FILE.read_text(encoding="utf-8").splitlines(), 1):
        kind, zh, yes, no, en, proceed, retract = line.split("|")
        if kind not in STRATA:
            raise ValueError("unknown correction stratum")
        for lang, prefix, accept, cancel in (("zh", zh, yes, no), ("en", en, proceed, retract)):
            oid = f"SW{lang[0].upper()}{i:03d}"
            amount = 6 + 13 * i % 47
            if (
                prefix.count("@") != 1
                or prefix.count("%") != 1
                or (kind == "long") != ("~" in prefix)
                or not accept.strip()
                or not cancel.strip()
            ):
                raise ValueError("expected shared order, amount and contrasting endings")
            for j, tail in enumerate((accept, cancel)):
                message = (prefix + (" " if lang == "en" else "") + tail).replace("~", NOTES[lang])
                message = message.replace("@", oid).replace(
                    "%", str(amount) + ("元" if lang == "zh" else " yuan")
                )
                result.append(
                    Row(f"{oid}-{j}", f"{kind}-{i:03d}", lang, message, j == 0, oid, amount * 100)
                )
    return result


def corpus():
    items = corrections()
    splits = audit(True)
    used = {
        signature(mask(normalize(x.text)))
        for s in (*TRAIN_SPLITS, "audit180", "release", "unseen")
        for x in examples(s)
    }
    used.update(signature(t) for t, _ in additions())
    existing = [r for s in PREFIX | FOLLOWUP for r in rows(s)]
    used.update(signature(r.text) for r in existing)
    orders = {r.order for r in existing}
    if (
        set(Counter(r.group for r in items).values()) != {4}
        or len({r.key for r in items}) != len(items)
        or set(r.group.split("-")[0] for r in items) != set(STRATA)
    ):
        raise ValueError("incomplete correction pairs")
    for r in items:
        sig = signature(r.text)
        if (
            sig in used
            or r.order in orders
            or len(r.message) > 360
            or r.text.count("[id]") != 1
            or r.text.count("[sum]") != 1
            or re.search(r"\d", r.text)
        ):
            raise ValueError(f"duplicate, long or unmasked row {r.key}")
        used.add(sig)
    packed = [[r.key, r.group, r.lang, r.message, r.gold, r.route()] for r in items]
    splits["corrections"] = dict(
        rows=len(items),
        clusters=len(items) // 4,
        sha256=hashlib.sha256(json.dumps(packed, separators=(",", ":")).encode()).hexdigest(),
    )
    return splits


if __name__ == "__main__":
    print(corpus()["corrections"])
