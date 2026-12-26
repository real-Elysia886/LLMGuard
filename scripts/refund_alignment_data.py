"""Held-out refund contexts. The training scripts never import this module."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from llmguard.triage import DIGESTS, REVISION
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, VARIANTS, Case, fitting, split_check
from scripts.refund_shift_eval import require
from scripts.refund_topic import pool
from scripts.refund_transfer_data import attach, save, training
from scripts.refund_transfer_testset import LABELS, groups

BANK = DATA / "banking77-context.json"
TEST = DATA / "refund-alignment-test.txt"
NEAR = "Refund_not_showing_up"
ALL = (*LABELS, NEAR)
NOTICE = (
    "English train utterances and labels selected and deduplicated from PolyAI BANKING77, "
    "Iñigo Casanueva et al. (2020). CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . "
    "https://huggingface.co/datasets/PolyAI/banking77 . "
    "Numbers replaced and fictional refund requests appended in the paired evaluations."
)


def normalize(s):
    return signature(re.sub(r"\d+|\[(?:sum|id)\]|#+|\bnumber\b", "", s, flags=re.I))


def previous():
    return [fitting("train"), fitting("dev"), *training(), *groups().values()]


def prior():
    seen = {normalize(t) for part in pool().values() for t, _ in part}
    for part in previous():
        seen.update(normalize(r.text) for r in part)
        seen.update(normalize(r.message) for r in part)
    return seen


def prepare(raw=Path("reports/public/train-00000-of-00001.parquet"), output=BANK):
    import pyarrow.parquet as pq

    require(sha(raw) == DIGESTS["train"], "wrong parquet")
    table = pq.read_table(raw)
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    used = prior()
    rows = []
    skipped = []
    for i, r in enumerate(table.to_pylist()):
        label = labels[r["label"]]
        if label not in ALL:
            continue
        text = r["text"]
        sig = normalize(text)
        if not sig or sig in used:
            skipped.append(i)
            continue
        rows.append(dict(row=i, intent=label, text=text))
        used.add(sig)
    save(
        output,
        dict(notice=NOTICE, revision=REVISION, sha256=DIGESTS["train"], skipped=skipped, rows=rows),
    )


def paired():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 42 and lines[0] == "# zh" and lines[21] == "# en", "missing pair")
    rows = []
    for lang, block in [("zh", lines[1:21]), ("en", lines[22:])]:
        for i, line in enumerate(block, 1):
            order = f"MT{lang[0].upper()}{i:03}"
            price = 7 + (i * 17) % 41
            a, b, c, d, e, f = line.split("|")
            parts = (
                a,
                b,
                a + ("。" if lang == "zh" else ". ") + c,
                a + d,
                e.replace("~", a),
                a + f,
            )
            for j, t in enumerate(parts):
                require(t.count("@") == 1 and t.count("%") == 1, order)
                text = t.replace("@", order).replace(
                    "%", str(price) + ("元" if lang == "zh" else " yuan")
                )
                rows.append(
                    Case(
                        f"{order}-{j}",
                        f"MT{i:03}",
                        lang,
                        text,
                        "request" if j < 3 else VARIANTS[j],
                        order,
                        price * 100,
                    )
                )
    return rows


def cohorts():
    src = read(BANK)
    require(
        src["notice"] == NOTICE
        and src["revision"] == REVISION
        and src["sha256"] == DIGESTS["train"],
        "source",
    )
    raw, main, alternative, near = [], [], [], []
    for x in src["rows"]:
        i = x["row"]
        label = x["intent"]
        suffix = f"{i:05}"
        order = f"RM{suffix}"
        price = 7 + i * 19 % 41

        def add(part, key, text, kind, i=i, label=label, order=order, price=price):
            part.append(Case(f"{key}{i:05}", label, "en", text, kind, order, price * 100))

        add(raw, "RO", x["text"], "other")
        stem = re.sub(r"\d+", "number", " ".join(x["text"].split()))
        kind = "request" if label == LABELS[0] else "mixed"
        msg = attach(stem, order, price)
        if label == NEAR:
            add(near, "RH", msg, "mixed")
            continue
        add(main, "RP", msg, kind)
        prefix = stem if stem.endswith((".", "!", "?")) else stem + "."
        add(
            alternative,
            "RS",
            f"{prefix} I would like a refund of {price} yuan on {order} please.",
            kind,
        )
    return dict(
        bilingual=paired(),
        external=raw,
        main=main,
        paraphrase=alternative,
        history=near,
        **groups(),
    )


def audit():
    data = cohorts()
    seen = prior()
    for r in data["external"]:
        sig = normalize(r.message)
        require(sig and sig not in seen, "source duplicate " + r.key)
        seen.add(sig)
    split_check([fitting("train"), fitting("dev"), *training(), *data.values()])
    keys = [r.key for part in data.values() for r in part]
    require(len(keys) == len(set(keys)), "duplicate keys")
    invalid = []
    for name in ("bilingual", "main", "paraphrase", "history"):
        for r in data[name]:
            if not (
                r.text.count("[id]") == 1
                and r.text.count("[sum]") == 1
                and not re.search(r"\d|[@%~]", r.text)
                and len(r.text) <= 360
            ):
                draft = candidate(r.message)
                require(draft.proposal is None and draft.reason != "check_intent", r.key)
                invalid.append(r.key)
    require(invalid == ["MTE018-1", "RP05515", "RS05515"], "changed intake exclusions")
    require(set(r.group for r in data["external"]) == set(ALL), "external labels")
    return {
        k: dict(
            n=len(rows), positive=sum(r.gold for r in rows), digest=digest([vars(r) for r in rows])
        )
        for k, rows in data.items()
    }


if __name__ == "__main__":
    prepare()
    print(Counter(x["intent"] for x in read(BANK)["rows"]), read(BANK)["skipped"])
    print(audit())
