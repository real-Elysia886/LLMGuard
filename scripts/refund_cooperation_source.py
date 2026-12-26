"""Bilingual paired contrast set. Jointly move both languages of a topic between splits."""

from __future__ import annotations

import argparse
import base64
import math
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_data import signature
from scripts.refund_history_data import pairs
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, Case, fingerprint, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack

TRAIN = DATA / "refund-cooperation-train.txt"
VECTOR = DATA / "refund-cooperation-train.json.gz"


def examples():
    data = pairs()
    values = {k: [] for k in ("train", "dev")}
    for group in ("new", "status"):
        for r in data[group]:
            values["dev" if int(r.group[2:]) % 4 == 0 else "train"].append(r)
    lines = TRAIN.read_text(encoding="utf8").splitlines()
    require(
        lines[0] == "# train" and lines[33] == "# dev" and len(lines) == 46, "contrast partition"
    )
    for mode, part in (("train", lines[1:33]), ("dev", lines[34:])):
        for i, line in enumerate(part):
            price = 7 + i * 13 % 41
            prefix = "D" if mode == "dev" else "T"
            lang = "en" if i % 2 else "zh"
            order = f"GC{prefix}{i:03}"
            tail = (
                f"。麻烦给{order}退回{price}元。"
                if not i % 2
                else f". Please refund me {price} yuan for {order}."
            )
            for j, (text, label) in enumerate(
                zip(line.split("|"), ("request", "other", "mixed", "withdraw"), strict=True)
            ):
                values[mode].append(
                    Case(
                        f"{order}-{j}",
                        f"G{prefix}{i // 2}",
                        lang,
                        text + tail,
                        label,
                        order,
                        price * 100,
                    )
                )
    split_check(values.values())
    seen = set()
    for part in values.values():
        for r in part:
            lead = signature(before(r.text))
            require(
                lead
                and lead not in seen
                and r.text.count("[id]") == r.text.count("[sum]") == 1
                and not any(x.isdigit() for x in r.text),
                r.key,
            )
            seen.add(lead)
    return values


def description(values):
    return {k: dict(n=len(rows), digest=fingerprint(rows)) for k, rows in values.items()}


def collect(a):
    data = examples()
    require(not a.path.exists(), "new path required")
    records = {}
    with encoder_for(a.cpu, a.base, a.server) as (enc, _):
        for part in data.values():
            for r in part:
                ids = enc.tokens(r.text)
                require(0 < len(ids) <= 128, "token budget")
                v = enc.embed(ids)
                records[r.key] = dict(n=len(ids), vector=base64.b64encode(PACK.pack(*v)).decode())
                if len(records) % 50 == 0:
                    print(r.key, len(records), enc.stats["minimum_available_mib"], flush=True)
    compress(
        a.path, dict(source=description(data), runtime=enc.stats, records=records, bank=sha(TRAIN))
    )


def vectors(path=VECTOR):
    data = examples()
    obj = unpack(path)
    runtime(obj["runtime"])
    require(
        obj["source"] == description(data)
        and obj["bank"] == sha(TRAIN)
        and {r.key for part in data.values() for r in part} == set(obj["records"]),
        "pair inputs",
    )
    out = {}
    for key, rows in data.items():
        out[key] = []
        for r in rows:
            item = obj["records"][r.key]
            v = PACK.unpack(base64.b64decode(item["vector"], validate=True))
            require(0 < item["n"] <= 128 and abs(math.hypot(*v) - 1) < 1e-4, "pair vector")
            out[key].append((r, v))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--path", type=Path, default=VECTOR)
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    if a.collect:
        collect(a)
    print({k: len(rows) for k, rows in vectors(a.path).items()})
