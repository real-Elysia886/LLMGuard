"""New assessment data only. The history model fit does not import this module."""

from __future__ import annotations

import json
import re
from pathlib import Path

from llmguard.triage import DIGESTS, REVISION
from scripts.qwen_base import FILES, sha
from scripts.refund_alignment import AlignmentAgent
from scripts.refund_alignment_data import BANK as TRAIN
from scripts.refund_alignment_data import NEAR, cohorts, normalize, prior
from scripts.refund_alignment_eval import PLAN as PRIOR
from scripts.refund_alignment_eval import TRIAL as PREVIOUS
from scripts.refund_eval import read
from scripts.refund_history_fit import MODEL, verify
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, ROOT, Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import attach, save
from scripts.refund_transfer_eval import collect_trial

BANK = DATA / "banking77-history.json"
TEST = DATA / "refund-history-test.txt"
PLAN = DATA / "refund-history-lock.json"
TRIAL = DATA / "refund-history-live.json.gz"
NOTICE = (
    "PolyAI BANKING77, Iñigo Casanueva et al. (2020), test split refund status selection. "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . "
    "https://huggingface.co/datasets/PolyAI/banking77 . "
    "Deduplication, digit replacement and added fictional carrier for paired variants."
)
STATES = ("fresh", "open", "paid", "unrelated", "closed")
GOAL = dict(
    retention=0.90,
    fewer_status_questions=True,
    external_no_increase=True,
    no_promotion=True,
    withdraw_questions=0,
    prior_calls=0,
    threads=2,
    tokens=128,
    calls=1,
)


def previous():
    return prior() | {normalize(x["text"]) for x in read(TRAIN)["rows"]}


def prepare(raw=Path("reports/public/test-00000-of-00001.parquet"), output=BANK):
    import pyarrow.parquet as pq

    require(sha(raw) == DIGESTS["test"], "wrong dataset")
    table = pq.read_table(raw)
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    used = previous()
    keep = []
    skips = []
    for i, x in enumerate(table.to_pylist()):
        if labels[x["label"]] != NEAR:
            continue
        sig = normalize(x["text"])
        if not sig or sig in used:
            skips.append(dict(row=i, reason="duplicate or empty normalized text"))
            continue
        keep.append(dict(row=i, text=x["text"]))
        used.add(sig)
    require(len(keep) + len(skips) == 40, "unexpected test partition")
    save(
        output,
        dict(
            notice=NOTICE,
            revision=REVISION,
            sha256=DIGESTS["test"],
            label=NEAR,
            rows=keep,
            skipped=skips,
        ),
    )


def pairs():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 66 and lines[0] == "# zh" and lines[33] == "# en", "missing pairs")
    groups = {k: [] for k in ("new", "status", "direct", "withdraw")}
    for lang, block in [("zh", lines[1:33]), ("en", lines[34:])]:
        for i, line in enumerate(block, 1):
            a, b, body = line.split("|")
            require(body.count("@") == 1 and body.count("%") == 1, "slots")
            zh = lang == "zh"
            oid = f"HS{lang[0].upper()}{i:03}"
            price = 7 + 13 * i % 43
            amount = str(price) + ("元" if zh else " yuan")
            request = body.replace("@", oid).replace("%", amount)

            def suffix(text, zh=zh, oid=oid, price=price):
                return f"{text}。请给{oid}退款{price}元。" if zh else attach(text, oid, price)

            end = (
                ("。决定不办了", "，请作废", "，先停一下", "。撤回刚才的申请")
                if zh
                else (". Hold it.", ", take that back.", ". Never mind.", ", forget about it.")
            )[i % 4]
            for j, (part, text) in enumerate(
                zip(groups, (suffix(a), suffix(b), request, request + end), strict=True)
            ):
                kind = ("request", "other", "request", "withdraw")[j]
                groups[part].append(
                    Case(f"{oid}-{j}", f"HS{i:03}", lang, text, kind, oid, 100 * price)
                )
    return groups


def groups():
    src = read(BANK)
    require(
        src["revision"] == REVISION
        and src["sha256"] == DIGESTS["test"]
        and src["notice"] == NOTICE
        and src["label"] == NEAR
        and len(src["rows"]) + len(src["skipped"]) == 40,
        "external selection",
    )
    ext, raw = [], []
    for x in src["rows"]:
        code = f"{x['row']:04}"
        order = f"HB{code}"
        price = 7 + x["row"] * 19 % 41
        stem = re.sub(r"\d+", "number", " ".join(x["text"].split()))
        raw.append(Case("HR" + code, NEAR, "en", x["text"], "other", order, 100 * price))
        ext.append(
            Case("HC" + code, NEAR, "en", attach(stem, order, price), "other", order, 100 * price)
        )
    return dict(**pairs(), external=ext, raw=raw)


def audit():
    g = groups()
    seen = previous()
    for x in read(BANK)["rows"]:
        key = normalize(x["text"])
        require(key and key not in seen, "duplicate external")
        seen.add(key)
    for line in TEST.read_text(encoding="utf8").splitlines():
        if not line.startswith("#"):
            for text in line.split("|")[:2]:
                key = normalize(text)
                require(key and key not in seen, "repeated prefix " + text)
                seen.add(key)
    split_check([*cohorts().values(), *g.values()])
    for k, part in g.items():
        if k != "raw":
            for r in part:
                require(
                    r.text.count("[id]") == r.text.count("[sum]") == 1
                    and len(r.text) <= 360
                    and not re.search(r"[\d%@]", r.text),
                    r.key + " slots " + r.text[:115],
                )
    return {k: dict(n=len(part), digest=digest([vars(r) for r in part])) for k, part in g.items()}


def manifest(lengths):
    verify()
    paths = [
        BANK,
        TRAIN,
        TEST,
        PRIOR,
        PREVIOUS,
        MODEL,
        ROOT / "docs" / "refund-history-goal.md",
        *(
            ROOT / "scripts" / f"refund_{s}.py"
            for s in (
                "history",
                "history_fit",
                "history_data",
                "alignment",
                "transfer_eval",
                "alignment_data",
            )
        ),
    ]
    require(all(sha(ROOT / k) == h for k, h in read(PRIOR)["files"].items()), "older dependencies")
    require(
        set(lengths) == {r.key for part in groups().values() for r in part}
        and all(type(n) is int and n > 0 for n in lengths.values()),
        "token coverage",
    )
    return dict(
        schema="llmguard.history.v1",
        files={s.relative_to(ROOT).as_posix(): sha(s) for s in paths},
        lengths=lengths,
        groups=audit(),
        goals=GOAL,
        states=list(STATES),
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer")
    t = Tokenizer.from_file(str(path))
    require(t.truncation is None, "unexpected truncation")
    obj = manifest({r.key: len(t.encode(r.text).ids) for part in groups().values() for r in part})
    save(PLAN, obj)
    print(len(obj["lengths"]), max(obj["lengths"].values()), read(BANK)["skipped"])


def verify_plan():
    plan = read(PLAN)
    require(digest(plan) == digest(manifest(plan["lengths"])), "changed trial")
    return plan


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("prepare", "freeze", "measure", "check"))
    p.add_argument("--journal", type=Path)
    p.add_argument("--output", type=Path, default=TRIAL)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
        print(audit())
    elif a.action == "freeze":
        freeze(a.base)
    elif a.action == "measure":
        collect_trial(a, verify_plan(), AlignmentAgent(), PLAN, groups())
    else:
        print(verify_plan()["groups"])
