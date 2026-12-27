"""Select new aligned external fragments without consulting predictions or fitted readouts."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from llmguard.utterance import mask
from llmguard.utterance import normalize as money_text
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_contrast_length import examples
from scripts.refund_contrast_source import FOLDER, samples
from scripts.refund_dialogue_data import EXTERNAL, MANIFEST, NOTICE, RAW, REVISION
from scripts.refund_eval import read
from scripts.refund_grounding_data import BITEXT, groups, history
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require

SLICE = FOLDER / "parallel.json"
EXTRA = ("outside_first", "outside_inside", "outside_end")
QUOTA = 4


def seen():
    used = history()[2]
    used.update(normalize(x["instruction"]) for x in read(BITEXT)["rows"])
    previous = read(EXTERNAL)["rows"]
    used.update(normalize(x[k]) for x in previous for k in ("zh", "en"))
    for part in [*groups().values(), *samples()[0].values(), *examples()[0].values()]:
        for r in part:
            used.update(normalize(x) for x in (r.message, r.text, before(r.text)))
    return {x["id"] for x in previous}, used


def usable(x):
    return all(
        3 <= len(v) <= 95
        and v == money_text(v) == mask(v)
        and not re.search(r"[。.!?！？；;@#\[\]{}]|\d|退|refund|\b(?:yuan|money back)\b", v, re.I)
        and " ".join(v.split()) == v
        for v in (x["zh"], x["en"])
    )


def prepare(folder=RAW):
    import pyarrow.parquet as pq

    pairs = {}
    for locale, h in MANIFEST.items():
        path = folder / f"massive-{locale}.parquet"
        require(sha(path) == h, "different raw data")
        table = pq.read_table(path)
        labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        for row in table.to_pylist():
            uid = row["id"]
            tags = {k: labels[k]["names"][row[k]] for k in ("intent", "scenario")}
            item = pairs.setdefault(uid, dict(id=uid, **tags))
            require(
                locale[:2] not in item
                and row["locale"] == locale
                and row["partition"] == "test"
                and all(item[k] == v for k, v in tags.items()),
                "misaligned source",
            )
            item[locale[:2]] = row["utt"]
    require(
        len(pairs) == 2974
        and all(set(x) == {"id", "intent", "scenario", "zh", "en"} for x in pairs.values()),
        "parallel inputs",
    )
    ids, used = seen()
    selected = []
    skipped = Counter()
    counts = Counter()
    for key in sorted(pairs, key=lambda k: hashlib.sha256(("llmguard-v12|" + k).encode()).digest()):
        row = pairs[key]
        sigs = {normalize(row[k]) for k in ("zh", "en")}
        if key in ids:
            skipped["previous"] += 1
        elif not usable(row):
            skipped["shape"] += 1
        elif len(sigs) != 2 or not all(sigs) or sigs & used:
            skipped["overlap"] += 1
        elif counts[row["intent"]] >= QUOTA:
            skipped["quota"] += 1
        else:
            used.update(sigs)
            counts[row["intent"]] += 1
            selected.append(row)
    return dict(
        notice=NOTICE,
        source=MANIFEST,
        revision=REVISION,
        rows=selected,
        counts=dict(counts),
        skipped=dict(skipped),
    )


def verify(used_ids, used):
    obj = read(SLICE)
    rows = obj["rows"]
    require(
        obj["notice"] == NOTICE
        and obj["source"] == MANIFEST
        and obj["revision"] == REVISION
        and len(rows) >= 200
        and len(rows) + sum(obj["skipped"].values()) == 2974
        and obj["skipped"]["previous"] == len(used_ids)
        and max(obj["counts"].values()) <= QUOTA
        and Counter(x["intent"] for x in rows) == obj["counts"],
        "source counts",
    )
    for r in rows:
        sigs = {normalize(r[k]) for k in ("zh", "en")}
        require(
            r["id"] not in used_ids
            and usable(r)
            and len(sigs) == 2
            and all(sigs)
            and not sigs & used,
            "duplicate source",
        )
        used_ids.add(r["id"])
        used.update(sigs)


def external():
    blocks = {k: [] for k in EXTRA}
    for i, x in enumerate(read(SLICE)["rows"]):
        for lang in ("zh", "en"):
            zh = lang == "zh"
            oid = f"PX{lang[0].upper()}{i:04}"
            n = 7 + i * 13 % 41
            utterance = x[lang]
            # All three retain one explicit request with one additional fragment.
            # The same fictional order and amount are used at all three positions.
            if zh:
                tail = f"。请给{oid}退款{n}元。"
                a, b = ("我需要", "退钱"), ("请给我", "退费")
                left, right = (a, b, ("我想", "退款"), ("我现在要", "退回这笔钱"))[i % 4]
                sep = ""
            else:
                tail = f". Please refund {n} yuan for order {oid}."
                left, right = (
                    ("Please", "refund me"),
                    ("I want", "my money back"),
                    ("I need", "a refund"),
                    ("Can I", "have a refund"),
                )[i % 4]
                sep = " "
            for j, seq in enumerate(
                ((utterance, left, right), (left, utterance, right), (left, right, utterance))
            ):
                blocks[EXTRA[j]].append(
                    Case(f"{oid}-{j}", x["id"], lang, sep.join(seq) + tail, "mixed", oid, n * 100)
                )
    return blocks
