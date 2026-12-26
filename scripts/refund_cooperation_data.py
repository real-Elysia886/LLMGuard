"""Separate authoring, provenance and input checks for the fifth experiment."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from llmguard.triage import DIGESTS, REVISION
from scripts.qwen_base import FILES, sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import cohorts, normalize
from scripts.refund_cooperation import ARMS
from scripts.refund_cooperation_fit import HEAD, verify
from scripts.refund_cooperation_source import TRAIN, VECTOR, examples
from scripts.refund_eval import read
from scripts.refund_history_data import BANK as OLD_TEST
from scripts.refund_history_data import PLAN as PRIOR
from scripts.refund_history_data import groups as fourth
from scripts.refund_history_data import previous
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, ROOT, Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import attach, save

BANK = DATA / "banking77-cooperation.json"
TEST = DATA / "refund-cooperation-test.txt"
LOCK = DATA / "refund-cooperation-lock.json"
TRIAL = DATA / "refund-cooperation-live.json.gz"
REPORT = DATA / "refund-cooperation-report.json"
LABELS = ("transaction_charged_twice", "reverted_card_payment?", "pending_transfer")
GROUPS = ("request", "history", "other", "withdraw", "direct")
GOAL = dict(
    better_context=True,
    better_zh=True,
    reduce_history=True,
    preserve_direct=True,
    wrong=0,
    withdrawal_asks=0,
    other_no_increase=True,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
NOTICE = (
    "PolyAI BANKING77, Iñigo Casanueva et al. (2020), test split. "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . "
    "https://huggingface.co/datasets/PolyAI/banking77 . "
    "Deduplication, digits replaced and fictional orders added for composites."
)


def seen():
    out = previous() | {normalize(row["text"]) for row in read(OLD_TEST)["rows"]}
    for part in [*cohorts().values(), *fourth().values(), *examples().values()]:
        for r in part:
            out.update(normalize(x) for x in (r.message, r.text, before(r.text)))
    return out


def prepare(raw=Path("reports/public/test-00000-of-00001.parquet"), output=BANK):
    import pyarrow.parquet as pq

    require(sha(raw) == DIGESTS["test"], "source")
    table = pq.read_table(raw)
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    existing = seen()
    keep = []
    skips = []
    for i, x in enumerate(table.to_pylist()):
        label = labels[x["label"]]
        if label not in LABELS:
            continue
        sig = normalize(x["text"])
        if not sig or sig in existing:
            skips.append(dict(row=i, group=label, reason="empty or normalized duplicate"))
        else:
            keep.append(dict(row=i, group=label, text=x["text"]))
            existing.add(sig)
    save(
        output,
        dict(notice=NOTICE, revision=REVISION, sha256=DIGESTS["test"], rows=keep, skipped=skips),
    )


def authored():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 66 and lines[0] == "# zh" and lines[33] == "# en", "pair count")
    parts = {k: [] for k in GROUPS}
    for lang, block in (("zh", lines[1:33]), ("en", lines[34:])):
        for i, line in enumerate(block, 1):
            zh = lang == "zh"
            topic, *prefixes = line.split("|")
            require(len(prefixes) == 4 and topic, "incomplete topic")
            order = f"GW{lang[0].upper()}{i:03}"
            price = 6 + (i * 11) % 43
            body = (
                (
                    f"请给{order}退款{price}元。",
                    f"请把{order}的{price}元退给我。",
                    f"请退我{order}这笔{price}元。",
                    f"{order}请退款{price}元给我。",
                )
                if zh
                else (
                    f"Please refund {price} yuan for order {order}.",
                    f"Refund {price} yuan on {order} please.",
                    f"Please send {price} yuan back for {order}.",
                    f"For {order} please refund me {price} yuan.",
                )
            )[i % 4]
            direct = (
                f"请给{order}的{topic}退款{price}元。"
                if zh
                else f"Please refund {price} yuan for the {topic} on {order}."
            )
            messages = [text + ("。" if zh else ". ") + body for text in prefixes] + [direct]
            for j, (group, msg) in enumerate(zip(GROUPS, messages, strict=True)):
                kind = ("request", "other", "mixed", "withdraw", "request")[j]
                parts[group].append(
                    Case(f"{order}-{j}", f"GW{i:03}", lang, msg, kind, order, 100 * price)
                )
    return parts


def groups():
    g = authored()
    data = read(BANK)
    require(
        data["notice"] == NOTICE
        and data["revision"] == REVISION
        and data["sha256"] == DIGESTS["test"]
        and Counter(x["group"] for x in data["rows"] + data["skipped"]) == {k: 40 for k in LABELS},
        "external source",
    )
    raw, combined = [], []
    for x in data["rows"]:
        code = f"{x['row']:04}"
        order = f"GX{code}"
        price = 9 + 13 * x["row"] % 39
        lead = re.sub(r"\d+", "number", " ".join(x["text"].split()))
        raw.append(Case("GR" + code, x["group"], "en", x["text"], "other", order, price * 100))
        combined.append(
            Case(
                "GP" + code,
                x["group"],
                "en",
                attach(lead, order, price),
                "mixed",
                order,
                price * 100,
            )
        )
    return dict(**g, raw=raw, paired=combined)


def audit():
    existing = seen()
    data = groups()
    for line in TEST.read_text(encoding="utf8").splitlines():
        if not line.startswith("#"):
            for prefix in line.split("|")[1:]:
                key = normalize(prefix)
                require(key and key not in existing, "duplicate lead " + prefix)
                existing.add(key)
    for x in read(BANK)["rows"]:
        key = normalize(x["text"])
        require(key and key not in existing, "repeated original")
        existing.add(key)
    split_check([*cohorts().values(), *fourth().values(), *data.values()])
    keys = [r.key for part in data.values() for r in part]
    require(len(set(keys)) == len(keys), "repeated ID")
    for name, part in data.items():
        if name not in ("raw", "paired"):
            for r in part:
                require(
                    r.text.count("[id]") == r.text.count("[sum]") == 1
                    and not any(x.isdigit() for x in r.text)
                    and len(r.text) <= 360,
                    "slots " + r.key + " " + r.text,
                )
    return {
        k: dict(n=len(rows), digest=digest([vars(r) for r in rows])) for k, rows in data.items()
    }


def manifest(lengths):
    model = verify()
    files = [
        HEAD,
        TRAIN,
        VECTOR,
        TEST,
        BANK,
        PRIOR,
        ROOT / "docs" / "refund-cooperation-goal.md",
        *(
            ROOT / "scripts" / f"refund_cooperation{suffix}.py"
            for suffix in ("", "_data", "_fit", "_source", "_eval")
        ),
    ]
    inherited = read(PRIOR)
    require(all(sha(ROOT / k) == v for k, v in inherited["files"].items()), "inherited inputs")
    require(
        {r.key for part in groups().values() for r in part} == set(lengths)
        and all(type(n) is int and n > 0 for n in lengths.values()),
        "token inventory",
    )
    return dict(
        schema="llmguard.cooperation.v1",
        arms=list(ARMS),
        selected=model["selected"],
        files={f.relative_to(ROOT).as_posix(): sha(f) for f in files},
        groups=audit(),
        lengths=lengths,
        goals=GOAL,
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer")
    tok = Tokenizer.from_file(str(path))
    require(tok.truncation is None, "truncation")
    plan = manifest(
        {r.key: len(tok.encode(r.text).ids) for part in groups().values() for r in part}
    )
    save(LOCK, plan)
    print(len(plan["lengths"]), max(plan["lengths"].values()), read(BANK)["skipped"])


def verified():
    plan = read(LOCK)
    require(plan == manifest(plan["lengths"]), "experiment changed")
    return plan
