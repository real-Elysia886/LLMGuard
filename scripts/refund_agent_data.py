"""Unseen paired scenarios and disjointness checks for the third routing experiment."""

from __future__ import annotations

import hashlib
import json
import re

from llmguard.contrast import examples
from llmguard.utterance import TRAIN_SPLITS, mask, normalize
from scripts.refund_corrections import corrections
from scripts.refund_data import FOLLOWUP, PREFIX, ROOT, Row, rows, signature
from scripts.refund_deploy import groups
from scripts.refund_pairs import additions
from scripts.refund_scenarios import SPLITS, scenarios

FRESH = ROOT / "evidence/refund-agent-fresh.txt"
N = 24


def fresh():
    lines = FRESH.read_text(encoding="utf8").splitlines()
    if len(lines) != 2 * (N + 1) or lines[0] != "# zh" or lines[N + 1] != "# en":
        raise ValueError("incomplete language pair")
    result = []
    for lang, block in (("zh", lines[1 : N + 1]), ("en", lines[N + 2 :])):
        for i, line in enumerate(block, 1):
            direct, confirm, withdraw, other = line.split("|")
            sep = " " if lang == "en" else ""
            order = f"AV{lang[0].upper()}{i:03d}"
            yuan = 9 + i * 11 % 37
            for j, text in enumerate(
                (direct, direct + sep + confirm, direct + sep + withdraw, other)
            ):
                if text.count("@") != 1 or text.count("%") != 1:
                    raise ValueError("expected one order and amount")
                message = text.replace("@", order).replace(
                    "%", str(yuan) + ("元" if lang == "zh" else " yuan")
                )
                result.append(
                    Row(f"{order}-{j}", f"AV{i:03d}", lang, message, j < 2, order, 100 * yuan)
                )
    return result


def batches():
    return {"fresh": fresh(), **{s: scenarios(s) for s in SPLITS}, **groups()}


def audit():
    seen = {
        signature(mask(normalize(x.text)))
        for s in (*TRAIN_SPLITS, "audit180", "release", "unseen")
        for x in examples(s)
    }
    seen.update(signature(t) for t, _ in additions())
    previous = (
        corrections()
        + [r for s in PREFIX | FOLLOWUP for r in rows(s)]
        + [r for s in SPLITS for r in scenarios(s)]
    )
    seen.update(signature(r.text) for r in previous)
    orders = {r.order for r in previous}
    data = fresh()
    for r in data:
        sig = signature(r.text)
        if (
            sig in seen
            or r.order in orders
            or r.text.count("[id]") != 1
            or r.text.count("[sum]") != 1
            or re.search(r"\d", r.text)
            or len(r.message) > 360
        ):
            raise ValueError(f"duplicate or unmasked {r.key} {r.text}")
        seen.add(sig)
    packed = [[r.key, r.group, r.lang, r.message, r.gold, r.order, r.cents] for r in data]
    return dict(
        groups=N,
        rows=len(data),
        sha256=hashlib.sha256(json.dumps(packed, separators=(",", ":")).encode()).hexdigest(),
    )
