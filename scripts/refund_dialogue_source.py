"""Promote round-five authored pairs to training. Encode missing rows only in training."""

from __future__ import annotations

import argparse
import base64
import math
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_cooperation_data import LOCK, TRIAL, authored
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack

MISSING = DATA / "refund-dialogue-complement.json.gz"


def pairs():
    return [r for name, part in authored().items() if name != "direct" for r in part]


def complement(a):
    require(not a.path.exists(), "fresh outputs")
    records = unpack(TRIAL)["records"]
    lengths = read(LOCK)["lengths"]
    values = {}
    with encoder_for(a.cpu, a.base, a.server) as (enc, _):
        for r in pairs():
            if records[r.key]["calls"]:
                continue
            ids = enc.tokens(r.text)
            require(0 < len(ids) == lengths[r.key] <= 128, "untruncated")
            values[r.key] = base64.b64encode(PACK.pack(*enc.embed(ids))).decode()
    compress(a.path, dict(source=sha(TRIAL), runtime=enc.stats, values=values))


def pairs_encoded(path=MISSING):
    doc = unpack(path)
    runtime(doc["runtime"])
    records = unpack(TRIAL)["records"]
    missing = doc["values"]
    require(
        doc["source"] == sha(TRIAL)
        and set(missing) == {r.key for r in pairs() if not records[r.key]["calls"]},
        "complement",
    )
    rows = {"train": [], "dev": []}
    seen = set()
    for r in pairs():
        lead = signature(before(r.text))
        require(lead and lead not in seen, "duplicate")
        seen.add(lead)
        v = PACK.unpack(
            base64.b64decode(records[r.key].get("vector", missing.get(r.key)), validate=True)
        )
        require(abs(math.hypot(*v) - 1) < 1e-4, "normalization")
        # Each group of eight includes two mixed topics across train/dev. Keep languages together.
        part = "dev" if int(r.group[2:]) % 4 == 2 else "train"
        rows[part].append((r, v))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--path", type=Path, default=MISSING)
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    if a.collect:
        complement(a)
    print({k: len(v) for k, v in pairs_encoded(a.path).items()})
