"""Paired MASSIVE hard negatives and independent authored business contrasts."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import FILES, sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_cooperation_data import GROUPS, seen
from scripts.refund_cooperation_data import LOCK as PREVIOUS
from scripts.refund_cooperation_data import TRIAL as SOURCE
from scripts.refund_cooperation_data import groups as old
from scripts.refund_dialogue import ARMS
from scripts.refund_dialogue_fit import MODEL, verify
from scripts.refund_dialogue_source import MISSING
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, ROOT, Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import save

REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"
RAW = Path("reports/public")
MANIFEST = {
    "zh-CN": "7eca92a47e6bffeec3fc7de751948b82904680353a42eef7e8c6fdbe89adb2db",
    "en-US": "c418da9a5f3a7425b5cf44941bcea032a31040dbda2da85e0dd9323785c7731e",
}
NOTICE = (
    "MASSIVE, Amazon Science, FitzGerald et al. (2022), based on SLURP. "
    "https://huggingface.co/datasets/AmazonScience/massive . "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . "
    "Selected test pairs only, without worker metadata. Digits replaced and fictional "
    "order instructions appended or wrapped around the utterance in composite tests."
)
EXTERNAL = DATA / "massive-dialogue.json"
TEST = DATA / "refund-dialogue-test.txt"
LOCK = DATA / "refund-dialogue-lock.json"
TRIAL = DATA / "refund-dialogue-live.json.gz"
REPORT = DATA / "refund-dialogue-report.json"
HOST = DATA / "refund-dialogue-host.json.gz"
GOAL = dict(
    more=True,
    more_zh=True,
    retain=True,
    wrong=0,
    withdraw_asks=0,
    other_no_increase=True,
    max_calls=1,
    max_tokens=128,
    threads=2,
    p95_ms=500,
)
VARIANTS = ("raw", "paired", "inserted")


def known():
    previous = seen()
    for part in old().values():
        for r in part:
            previous.update(normalize(x) for x in (r.text, r.message, before(r.text)))
    return previous


def prepare(raw=RAW, output=EXTERNAL):
    import pyarrow.parquet as pq

    source = {}
    for code, h in MANIFEST.items():
        f = raw / f"massive-{code}.parquet"
        require(sha(f) == h, code + " wrong partition")
        t = pq.read_table(f)
        features = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
        rows = {}
        for r in t.to_pylist():
            require(
                r["partition"] == "test" and r["locale"] == code and r["id"] not in rows,
                code + " inventory",
            )
            rows[r["id"]] = dict(
                scenario=features["scenario"]["names"][r["scenario"]],
                intent=features["intent"]["names"][r["intent"]],
                text=r["utt"],
            )
        source[code] = rows
    a, b = source.values()
    require(set(a) == set(b) and len(a) == 2974, "parallel coverage")
    existing = known()
    counts = Counter()
    skipped = Counter()
    selected = []
    for uid in sorted(a, key=lambda k: hashlib.sha256(("llmguard-v6|" + k).encode()).digest()):
        x, y = a[uid], b[uid]
        intent = x["intent"]
        require(intent == y["intent"] and x["scenario"] == y["scenario"], "alignment")
        sigs = {normalize(s["text"]) for s in (x, y)}
        if not all(sigs) or len(sigs) != 2 or existing & sigs:
            skipped["empty_or_seen"] += 1
        elif any(len(s["text"]) > 240 or re.search(r"\S+@\S+|\d{6,}", s["text"]) for s in (x, y)):
            skipped["length_or_contact"] += 1
        elif counts[intent] >= 10:
            skipped["per_intent_limit"] += 1
        else:
            selected.append(
                dict(id=uid, intent=intent, scenario=x["scenario"], zh=x["text"], en=y["text"])
            )
            existing.update(sigs)
            counts[intent] += 1
    save(
        output,
        dict(
            notice=NOTICE,
            sha256=MANIFEST,
            revision=REVISION,
            population=2974,
            skipped=dict(skipped),
            counts=dict(counts),
            rows=selected,
        ),
    )


def authored():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 66 and lines[0] == "# zh" and lines[33] == "# en", "missing rows")
    parts = {k: [] for k in GROUPS}
    for lang, block in (("zh", lines[1:33]), ("en", lines[34:])):
        for i, line in enumerate(block, 1):
            topic, *phrases = line.split("|")
            zh = lang == "zh"
            code = f"JD{lang[0].upper()}{i:03}"
            amount = 7 + i * 17 % 41
            if zh:
                tail = (
                    f"请给{code}退款{amount}元。",
                    f"请为{code}退还{amount}元。",
                    f"订单{code}请退给我{amount}元。",
                    f"帮我退回{code}的{amount}元。",
                )[i % 4]
                direct = f"{topic}请给{code}退款{amount}元。"
            else:
                tail = (
                    f"Please refund {amount} yuan for order {code}.",
                    f"Please refund me {amount} yuan on {code}.",
                    f"Please return {amount} yuan for order {code}.",
                    f"For {code} I request a refund of {amount} yuan.",
                )[i % 4]
                direct = f"Please refund {amount} yuan for {topic} under {code}."
            full = [t + ("。" if zh else ". ") + tail for t in phrases] + [direct]
            for j, (k, msg) in enumerate(zip(parts, full, strict=True)):
                kind = ("request", "other", "mixed", "withdraw", "request")[j]
                parts[k].append(
                    Case(f"{code}-{j}", f"JD{i:03}", lang, msg, kind, code, 100 * amount)
                )
    return parts


def external():
    doc = read(EXTERNAL)
    rows = doc["rows"]
    require(
        doc["notice"] == NOTICE
        and doc["sha256"] == MANIFEST
        and doc["revision"] == REVISION
        and doc["population"] == len(rows) + sum(doc["skipped"].values()) == 2974
        and len({x["id"] for x in rows}) == len(rows)
        and Counter(x["intent"] for x in rows) == doc["counts"]
        and max(doc["counts"].values()) <= 10,
        "external coverage",
    )
    parts = {k: [] for k in VARIANTS}
    for i, row in enumerate(rows):
        for lang in ("zh", "en"):
            zh = lang == "zh"
            order = f"JM{lang[0].upper()}{i:04}"
            price = 8 + 17 * i % 39
            raw = row[lang]
            lead = re.sub(r"\d+", "数字" if zh else "number", " ".join(raw.split())).rstrip(
                ".!?。！？ "
            )
            tail = (
                f"。请给{order}退款{price}元。"
                if zh
                else f". Please refund {price} yuan for order {order}."
            )
            opening = (
                ("我想退款，", "我需要退钱。")
                if zh
                else ("I'd like a refund, ", "I want my money back. ")
            )[i % 2]
            for j, (name, msg) in enumerate(
                zip(parts, (raw, lead + tail, opening + lead + tail), strict=True)
            ):
                parts[name].append(
                    Case(
                        f"{order}-{j}",
                        row["intent"],
                        lang,
                        msg,
                        "other" if j == 0 else "mixed",
                        order,
                        price * 100,
                    )
                )
    return parts


def groups():
    return {**authored(), **external()}


def audit():
    parts = groups()
    existing = known()
    for line in TEST.read_text(encoding="utf8").splitlines():
        if not line.startswith("#"):
            for s in line.split("|")[1:]:
                sig = normalize(s)
                require(sig and sig not in existing, "duplicate prefix " + s)
                existing.add(sig)
    for r in parts["raw"]:
        sig = normalize(r.message)
        require(sig and sig not in existing, "duplicate utterance " + r.key)
        existing.add(sig)
    split_check([*old().values(), *parts.values()])
    inventory = {}
    for name, rows in parts.items():
        ambiguous = []
        for r in rows:
            if name == "raw":
                continue
            if (
                r.text.count("[id]") != 1
                or r.text.count("[sum]") != 1
                or re.search(r"\d", r.text)
                or len(r.text) > 360
            ):
                require(candidate(r.message).reason == "ambiguous", "unprotected slots " + r.key)
                ambiguous.append(r.key)
        inventory[name] = dict(
            n=len(rows), digest=digest([vars(r) for r in rows]), ambiguous=ambiguous
        )
    return inventory


def manifest(lengths):
    doc = verify()
    paths = [
        PREVIOUS,
        SOURCE,
        TEST,
        EXTERNAL,
        MODEL,
        MISSING,
        ROOT / "docs" / "refund-dialogue-goal.md",
        *(
            ROOT / "scripts" / f"refund_dialogue{x}.py"
            for x in ("", "_fit", "_source", "_data", "_eval")
        ),
        ROOT / "scripts" / "refund_cooperation_check.py",
        ROOT / "scripts" / "refund_history_check.py",
    ]
    require(
        all(sha(ROOT / k) == v for k, v in read(PREVIOUS)["files"].items()), "dependencies changed"
    )
    require(
        {r.key for part in groups().values() for r in part} == set(lengths)
        and all(type(n) is int and n > 0 for n in lengths.values()),
        "lengths",
    )
    return dict(
        schema="llmguard.dialogue.lock.v1",
        groups=audit(),
        lengths=lengths,
        arms=list(ARMS),
        files={f.relative_to(ROOT).as_posix(): sha(f) for f in paths},
        selected=doc["selected"],
        goals=GOAL,
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer")
    t = Tokenizer.from_file(str(path))
    require(t.truncation is None, "truncation")
    plan = manifest({r.key: len(t.encode(r.text).ids) for part in groups().values() for r in part})
    save(LOCK, plan)
    print(len(plan["lengths"]), max(plan["lengths"].values()))


def verified():
    plan = read(LOCK)
    require(plan == manifest(plan["lengths"]), "changed inputs")
    return plan
