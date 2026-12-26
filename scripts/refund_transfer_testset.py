"""Versioned external controls and independent authored pairs for transfer evaluation."""

from __future__ import annotations

import re
from pathlib import Path

from llmguard.triage import DIGESTS, REVISION
from scripts.qwen_base import sha
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, Case, evaluation, fitting, split_check
from scripts.refund_transfer_data import SOURCE, attach, save, training

BANK = DATA / "banking77-refund.json"
TEST = DATA / "refund-transfer-test.txt"
LABELS = (
    "request_refund",
    "card_arrival",
    "card_payment_not_recognised",
    "balance_not_updated_after_bank_transfer",
)
NOTICE = (
    "Selection of 160 original English test utterances and label names from "
    "PolyAI BANKING77, Iñigo Casanueva et al. (2020). CC BY 4.0, "
    "https://creativecommons.org/licenses/by/4.0/ . "
    "https://huggingface.co/datasets/PolyAI/banking77"
)


def prepare(raw=Path("reports/public/test-00000-of-00001.parquet"), output=BANK):
    import json

    import pyarrow.parquet as pq

    if sha(raw) != DIGESTS["test"]:
        raise ValueError("BANKING77 revision")
    table = pq.read_table(raw)
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    rows = [
        dict(row=i, intent=labels[r["label"]], text=r["text"])
        for i, r in enumerate(table.to_pylist())
        if labels[r["label"]] in LABELS
    ]
    save(output, dict(notice=NOTICE, revision=REVISION, sha256=DIGESTS["test"], rows=rows))


def external():
    obj = read(BANK)
    if obj["revision"] != REVISION or obj["sha256"] != DIGESTS["test"] or obj["notice"] != NOTICE:
        raise ValueError("external source")
    raw, contextual, alternative = [], [], []
    for label in LABELS:
        part = [x for x in obj["rows"] if x["intent"] == label]
        if len(part) != 40:
            raise ValueError("external counts")
        for i, x in enumerate(part):
            suffix = f"{x['row']:04}"
            oid = "BK" + suffix
            price = 7 + (i * 17) % 40
            raw.append(Case("BR" + suffix, label, "en", x["text"], "other", oid, price * 100))
            # Neutralize pre-existing numbers before attaching the fictional order.
            clean = re.sub(r"\d+", "number", " ".join(x["text"].split()))
            kind = "request" if label == LABELS[0] else "mixed"
            contextual.append(
                Case("BC" + suffix, label, "en", attach(clean, oid, price), kind, oid, price * 100)
            )
            stem = clean if clean.endswith((".", "?", "!")) else clean + "."
            text = f"{stem} I want {price} yuan back on order {oid} please."
            alternative.append(Case("BA" + suffix, label, "en", text, kind, oid, price * 100))
    return raw, contextual, alternative


def paired_topics():
    lines = TEST.read_text(encoding="utf8").splitlines()
    if len(lines) != 50 or lines[0] != "# zh" or lines[25] != "# en":
        raise ValueError("missing pair")
    cases = []
    labels = ("request", "request", "request", "withdraw", "other", "mixed")
    for lang, block in [("zh", lines[1:25]), ("en", lines[26:])]:
        for i, line in enumerate(block, 1):
            order = f"FT{lang[0].upper()}{i:03}"
            price = 8 + i * 13 % 39
            body, casual, confirm, stop, quote, extra = line.split("|")
            dot = "。" if lang == "zh" else ". "
            variants = (
                body,
                casual,
                body + dot + confirm,
                body + stop,
                quote.replace("~", body),
                body + extra,
            )
            for j, (text, kind) in enumerate(zip(variants, labels, strict=True)):
                if text.count("@") != 1 or text.count("%") != 1:
                    raise ValueError(order)
                message = text.replace("@", order).replace(
                    "%", f"{price}元" if lang == "zh" else f"{price} yuan"
                )
                cases.append(
                    Case(f"{order}-{j}", f"FT{i:03}", lang, message, kind, order, price * 100)
                )
    return cases


def groups():
    raw, paired, variant = external()
    return dict(
        fresh=paired_topics(), banking=raw, paired=paired, alternative=variant, **evaluation()
    )


def audit():
    data = groups()
    seen = [fitting("train"), fitting("dev"), *training()]
    split_check(
        [
            *seen,
            data["fresh"],
            data["banking"],
            data["paired"],
            data["alternative"],
            data["novel"],
            data["mixed"],
            data["regression"],
            data["raw"],
        ]
    )
    original = {signature(x["instruction"]) for x in read(SOURCE)["cases"]}
    if any(signature(r.message) in original for r in data["banking"]):
        raise ValueError("repeated external instruction")
    keys = [r.key for rows in data.values() for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    for name in ("fresh", "paired", "alternative"):
        for r in data[name]:
            if (
                r.text.count("[id]") != 1
                or r.text.count("[sum]") != 1
                or re.search(r"[\d@~]", r.text)
                or len(r.text) > 360
            ):
                raise ValueError(r.key)
    return {
        k: dict(
            n=len(rows), positive=sum(r.gold for r in rows), digest=digest([vars(r) for r in rows])
        )
        for k, rows in data.items()
    }


if __name__ == "__main__":
    prepare()
    print(audit())
