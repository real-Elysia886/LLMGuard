"""Independent speaker/intent pairs with a source- and topic-level audit."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_dialogue_data import LOCK as EARLIER
from scripts.refund_dialogue_data import TRIAL as BASELINE
from scripts.refund_dialogue_data import groups as regression
from scripts.refund_dialogue_data import known
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, ROOT, Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import NOTICE, SOURCE, attach, save

TEST = DATA / "refund-handoff-test.txt"
EXTERNAL = DATA / "bitext-handoff.json"
LOCK = DATA / "refund-handoff-lock.json"
TRIAL = DATA / "refund-handoff-live.json.gz"
REPORT = DATA / "refund-handoff-report.json"
HOST = DATA / "refund-handoff-host.json.gz"
STRESS = (
    "track_refund",
    "check_refund_policy",
    "change_order",
    "get_invoice",
    "check_payment_methods",
    "delivery_options",
)
KINDS = {
    "self": "request",
    "casual": "request",
    "relay": "other",
    "retold": "other",
    "history": "other",
    "withdraw": "withdraw",
    "mixed": "mixed",
    "direct": "request",
}
GOALS = dict(
    retention=0.90,
    wrong=0,
    withdraw_asks=0,
    relay_asks=0,
    save=0.90,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
PRIOR_TEXT = tuple(
    DATA / f"refund-{s}.txt"
    for s in (
        "shift-test",
        "transfer-test",
        "transfer-topics",
        "alignment-test",
        "history-test",
        "cooperation-train",
        "cooperation-test",
        "dialogue-test",
        "train",
        "dev",
        "test",
        "stress",
        "challenge",
        "corrections",
        "agent-fresh",
        "intent-test",
        "inquiry-test",
    )
)


def topics():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 50 and lines[0] == "# zh" and lines[25] == "# en", "pairs")
    for lang, block in (("zh", lines[1:25]), ("en", lines[26:])):
        for i, line in enumerate(block, 1):
            topic, *leads = line.split("|")
            require(len(leads) == 7 and all(t.strip() for t in (topic, *leads)), "invalid contrast")
            yield lang, i, topic, leads


def authored():
    parts = {k: [] for k in KINDS}
    for lang, i, topic, leads in topics():
        oid = f"RP{lang[0].upper()}{i:03}"
        price = 11 + 13 * i % 36
        if lang == "zh":
            suffix = ("请把@的%退回。", "请给@退款%。", "麻烦退我@这笔%。", "@请退给我%。")[i % 4]
            tail = "。" + suffix.replace("@", oid).replace("%", f"{price}元")
            direct = f"请给{oid}的{topic}退款{price}元。"
        else:
            suffix = (
                "Please refund % for order @.",
                "I request a refund of % on @.",
                "Please refund me % on @.",
                "Please return % for @.",
            )[i % 4]
            tail = ". " + suffix.replace("@", oid).replace("%", f"{price} yuan")
            direct = f"Please refund {price} yuan for {topic} on {oid}."
        messages = [x + tail for x in leads] + [direct]
        for j, (name, message) in enumerate(zip(KINDS, messages, strict=True)):
            parts[name].append(
                Case(f"{oid}-{j}", f"RP{i:03}", lang, message, KINDS[name], oid, price * 100)
            )
    return parts


def previous():
    used = known()
    for part in regression().values():
        for r in part:
            used.update(normalize(x) for x in (r.message, r.text, before(r.text)))
    used.update(normalize(x["instruction"]) for x in read(SOURCE)["cases"])
    return used


def prepare(raw, output=EXTERNAL):
    prior = read(SOURCE)
    require(sha(raw) == prior["source_sha256"], "Bitext source changed")
    taken = {x["row"] for x in prior["cases"]}
    used = previous()
    counts = Counter()
    skipped = Counter()
    examples = []
    with raw.open(encoding="utf-8-sig", newline="") as f:
        rows = [(i, x) for i, x in enumerate(csv.DictReader(f)) if x["intent"] in STRESS]
    for i, x in sorted(rows, key=lambda p: hashlib.sha256(f"llmguard-v7-{p[0]}".encode()).digest()):
        g = x["intent"]
        value = re.sub(r"\{\{[^{}]*\}\}", "detail", x["instruction"])
        text = " ".join(re.sub(r"\d+", "number", value).split())
        sig = normalize(text)
        if i in taken:
            skipped["previous_row"] += 1
        elif not sig or sig in used:
            skipped["normalized_overlap"] += 1
        elif len(text) > 240 or "@" in text:
            skipped["length_or_contact"] += 1
        elif counts[g] >= 40:
            skipped["limit"] += 1
        else:
            examples.append(dict(row=i, instruction=text, intent=g))
            counts[g] += 1
            used.add(sig)
    require(counts == {g: 40 for g in STRESS}, "insufficient pool")
    save(
        output,
        dict(
            notice=NOTICE,
            source_sha256=sha(raw),
            rows=examples,
            inventory=len(rows),
            selections=dict(counts),
            skipped=dict(skipped),
        ),
    )


def groups():
    doc = read(EXTERNAL)
    rows = doc["rows"]
    prior = read(SOURCE)
    require(
        doc["notice"] == NOTICE
        and doc["source_sha256"] == prior["source_sha256"]
        and not {x["row"] for x in prior["cases"]} & {x["row"] for x in rows}
        and len({x["row"] for x in rows}) == len(rows)
        and doc["inventory"] == len(rows) + sum(doc["skipped"].values())
        and Counter(x["intent"] for x in rows) == doc["selections"] == {g: 40 for g in STRESS},
        "external source",
    )
    parts = authored()
    for x in rows:
        i = x["row"]
        oid = f"RO{i:05}"
        price = 10 + (i * 13) % 33
        message = attach(x["instruction"], oid, price)
        parts.setdefault(x["intent"], []).append(
            Case(oid, x["intent"], "en", message, "mixed", oid, price * 100)
        )
    return parts


def audit(parts):
    used = previous()
    history = [p.read_text(encoding="utf8").casefold() for p in PRIOR_TEXT]
    names = set()
    for _lang, _i, topic, leads in topics():
        require(
            topic.casefold() not in names and not any(topic.casefold() in s for s in history),
            "known topic " + topic,
        )
        names.add(topic.casefold())
        for text in leads:
            sig = normalize(text)
            require(sig and sig not in used, "seen prefix " + text)
            used.add(sig)
    for x in read(EXTERNAL)["rows"]:
        sig = normalize(x["instruction"])
        require(sig and sig not in used, "known external item")
        used.add(sig)
    split_check([*regression().values(), *parts.values()])
    for name in KINDS:
        for r in parts[name]:
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1
                and not re.search(r"\d", r.text)
                and len(r.text) <= 360,
                "slots " + r.key + " " + r.text,
            )
    return {
        k: dict(n=len(rows), digest=digest([vars(r) for r in rows])) for k, rows in parts.items()
    }


def manifest(lengths):
    parts = groups()
    keys = [r.key for rows in parts.values() for r in rows]
    require(
        set(keys) == set(lengths)
        and len(keys) == len(lengths)
        and all(type(n) is int and n > 0 for n in lengths.values()),
        "lengths",
    )
    require(all(sha(ROOT / k) == v for k, v in read(EARLIER)["files"].items()), "previous freeze")
    files = [
        EARLIER,
        BASELINE,
        SOURCE,
        EXTERNAL,
        TEST,
        *PRIOR_TEXT,
        ROOT / "docs" / "refund-handoff-goal.md",
        *(
            ROOT / "scripts" / f"refund_{x}.py"
            for x in (
                "handoff",
                "handoff_data",
                "handoff_eval",
                "dialogue_check",
                "dialogue_host",
                "dialogue_race",
                "cooperation_eval",
            )
        ),
    ]
    return dict(
        schema="llmguard.handoff.lock.v1",
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        goals=GOALS,
        groups=audit(parts),
        lengths=lengths,
        channels=[e.value for e in Origin],
    )


def freeze(base):
    from tokenizers import Tokenizer

    tokenizer = base / "tokenizer.json"
    require(sha(tokenizer) == FILES["tokenizer.json"][1], "tokenizer")
    t = Tokenizer.from_file(str(tokenizer))
    require(t.truncation is None, "truncation")
    lengths = {r.key: len(t.encode(r.text).ids) for rows in groups().values() for r in rows}
    plan = manifest(lengths)
    save(LOCK, plan)
    print(len(lengths), max(lengths.values()))


def verified():
    plan = read(LOCK)
    require(digest(plan) == digest(manifest(plan["lengths"])), "changed plan")
    return plan


def default_raw():
    (path,) = Path("reports/public").glob("Bitext*27K*.csv")
    return path
