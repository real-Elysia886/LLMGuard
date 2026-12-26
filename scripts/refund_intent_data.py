"""Separate matched training edits and an independently written synthetic stress split."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from llmguard.contrast import examples
from llmguard.utterance import TRAIN_SPLITS, mask, normalize
from scripts.refund_agent_data import batches
from scripts.refund_data import PREFIX, ROOT, Row, rows, signature
from scripts.refund_pairs import additions
from scripts.refund_scenarios import INTENTS

# Only the positive seed of a train or dev group is reused. Trim existing confirmations
# from these seeds, otherwise "direct" already contains a final assent.
TRIM = {
    "STZ025-0",
    "STZ031-0",
    "STE025-0",
    "STE029-0",
    "STE032-0",
    "SDZ006-0",
    "SDE004-0",
    "SDE006-0",
    "SDE010-0",
}
N = 20
STRESS = ROOT / "evidence/refund-intent-test.txt"
EDITS = ROOT / "evidence/refund-intent-edits.txt"


def records(path, headers, n):
    lines = path.read_text(encoding="utf8").splitlines()
    if len(lines) != (n + 1) * len(headers):
        raise ValueError(f"wrong number of rows in {path.name}")
    result = {}
    for i, name in enumerate(headers):
        k = i * (n + 1)
        if lines[k] != "# " + name:
            raise ValueError("missing paired language block")
        result[name] = [s.split("|") for s in lines[k + 1 : k + n + 1]]
    return result


def materialize(row, templates, variant):
    for j, text in enumerate(templates):
        if text.count("@") != 1 or text.count("%") != 1:
            raise ValueError("one order and price required")
        msg = text.replace("@", row.order).replace(
            "%", str(row.cents // 100) + ("元" if row.lang == "zh" else " yuan")
        )
        yield Row(
            f"{row.order}-{variant}-{j}", row.group, row.lang, msg, j < 2, row.order, row.cents
        )


def expansion(split):
    if split not in ("train", "dev"):
        raise ValueError("use only train or dev for fitting")
    edits = records(EDITS, ["train zh", "train en", "dev zh", "dev en"], 16)
    result = []
    for r in rows(split):
        if not r.gold:
            continue
        original = r.message
        if r.key in TRIM:
            split_at = max(
                original.rfind("?"), original.rfind("？"), original.rfind(".", 0, len(original) - 1)
            )
            if split_at < 0:
                raise ValueError(r.key)
            original = original[: split_at + 1]
        base = original.replace(r.order, "@").replace(
            str(r.cents // 100) + ("元" if r.lang == "zh" else " yuan"), "%"
        )
        idx = int(r.group[-3:]) - 1
        sep = "" if r.lang == "zh" else " "
        variants = edits[f"{split} {r.lang}"]
        for offset in [0, 7] if split == "train" else [0]:
            alt, yes, no, other = variants[(idx + offset) % 16]
            direct = base if not offset else alt.replace("~", base)
            sequence = [direct, direct + sep + yes, direct + sep + no, other.replace("~", direct)]
            result.extend(materialize(r, sequence, str(offset)))
    return result


def stress(path=STRESS, n=N, prefix="IR", step=13):
    data = records(path, ["zh", "en"], n)
    result = []
    for lang, block in data.items():
        for i, (direct, yes, no, other) in enumerate(block, 1):
            group = f"{prefix}{i:03d}"
            order = f"{prefix}{lang[0].upper()}{i:03d}"
            r = Row(order, group, lang, "", False, order, (7 + (i * step) % 39) * 100)
            sep = "" if lang == "zh" else " "
            result.extend(
                materialize(
                    r,
                    [direct, direct + sep + yes, direct + sep + no, other.replace("~", direct)],
                    "t",
                )
            )
    return result


def label(row):
    return INTENTS[int(row.key[-1])]


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def audit(extra=()):
    prior = [r for s in PREFIX for r in rows(s)] + [r for b in batches().values() for r in b]
    forbidden = {signature(r.text) for r in prior}
    forbidden.update(
        signature(mask(normalize(r.text)))
        for s in (*TRAIN_SPLITS, "audit180", "release", "unseen")
        for r in examples(s)
    )
    forbidden.update(signature(x) for x, _ in additions())
    previous = {r.order for r in prior}
    owners = {}
    results = {}
    for s, items in (
        ("train", expansion("train")),
        ("dev", expansion("dev")),
        ("test", stress()),
        *extra,
    ):
        packed = []
        for r in items:
            sig = signature(r.text)
            if (
                sig in owners
                or (s not in ("train", "dev") and (sig in forbidden or r.order in previous))
                or r.text.count("[id]") != 1
                or r.text.count("[sum]") != 1
                or re.search(r"[0-9@%~]", r.text)
                or len(r.message) > 360
            ):
                raise ValueError(f"duplicate or unsafe {r.key} {owners.get(sig)} {r.text}")
            owners[sig] = s
            packed.append([r.key, r.group, r.lang, r.message, label(r), r.order, r.cents])
        sizes = Counter((r.lang, label(r)) for r in items)
        if (
            len(sizes) != 8
            or len(set(sizes.values())) != 1
            or len(set(r.key for r in items)) != len(items)
        ):
            raise ValueError("unbalanced intents")
        results[s] = dict(n=len(items), groups=len({r.group for r in items}), sha256=digest(packed))
    return results
