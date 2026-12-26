"""A separate test and stress bank with shared amounts and four intents per language."""

from __future__ import annotations

import hashlib
import json
import re

from llmguard.contrast import examples
from llmguard.utterance import TRAIN_SPLITS, mask, normalize
from scripts.refund_corrections import corrections
from scripts.refund_data import FOLLOWUP, PREFIX, ROOT, Row, rows, signature
from scripts.refund_pairs import additions

SPLITS = {"context": ("SN", 32), "edge": ("SXE", 12)}
INTENTS = ("direct", "confirm", "withdraw", "other")


def scenarios(split):
    code, n = SPLITS[split]
    lines = (ROOT / "evidence" / f"refund-{split}.txt").read_text(encoding="utf8").splitlines()
    if len(lines) != 2 * (n + 1) or lines[0] != "# zh" or lines[n + 1] != "# en":
        raise ValueError("expected matching scenario blocks")
    result = []
    for lang, block in (("zh", lines[1 : n + 1]), ("en", lines[n + 2 :])):
        for i, line in enumerate(block, 1):
            direct, yes, no, other = line.split("|")
            sep = " " if lang == "en" else ""
            order = f"{code}{lang[0].upper()}{i:03d}"
            value = 8 + (i * 7) % 41
            for j, template in enumerate((direct, direct + sep + yes, direct + sep + no, other)):
                if template.count("@") != 1 or template.count("%") != 1:
                    raise ValueError("expected exactly one amount and order")
                message = template.replace("@", order).replace(
                    "%", str(value) + ("元" if lang == "zh" else " yuan")
                )
                result.append(
                    Row(f"{order}-{j}", f"{code}{i:03d}", lang, message, j < 2, order, value * 100)
                )
    return result


def audit():
    used = {
        signature(mask(normalize(x.text)))
        for s in (*TRAIN_SPLITS, "audit180", "release", "unseen")
        for x in examples(s)
    }
    used.update(signature(t) for t, _ in additions())
    previous = corrections() + [r for split in PREFIX | FOLLOWUP for r in rows(split)]
    used.update(signature(r.text) for r in previous)
    orders = {r.order for r in previous}
    result = {}
    for split, (_, n) in SPLITS.items():
        batch = scenarios(split)
        new = {r.order for r in batch}
        if new & orders or len(new) != 2 * n or len({r.key for r in batch}) != 8 * n:
            raise ValueError("order overlap or duplicate id")
        orders.update(new)
        for r in batch:
            sig = signature(r.text)
            if (
                sig in used
                or r.text.count("[id]") != 1
                or r.text.count("[sum]") != 1
                or re.search(r"\d", r.text)
            ):
                raise ValueError(f"duplicate or unmasked {r.key} {r.text}")
            used.add(sig)
        raw = [[r.key, r.group, r.lang, r.message, r.gold, r.route()] for r in batch]
        result[split] = dict(
            rows=len(raw),
            groups=n,
            sha256=hashlib.sha256(json.dumps(raw, separators=(",", ":")).encode()).hexdigest(),
        )
    return result


if __name__ == "__main__":
    print(audit())
