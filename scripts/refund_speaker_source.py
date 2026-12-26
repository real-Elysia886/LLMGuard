"""Make paired speaker examples and cache complete masked Q8 vectors on CPU."""

from __future__ import annotations

import argparse
import base64
import json
import math
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_handoff_data import TRIAL as PRIOR
from scripts.refund_handoff_data import authored
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_eval import resume

TRAIN = DATA / "refund-speaker-train.txt"
VECTORS = DATA / "refund-speaker-vectors.json.gz"


def variants(topic, person, document, zh, train):
    t, p, d = topic, person, document
    if zh and train:
        return (
            (f"我想要{t}退款", f"我替{p}要{t}退款", f"{d}上有我想要{t}退款几个字"),
            (f"我要申请退还{t}费用", f"我代{p}申请退还{t}费用", f"{p}提过我要申请退还{t}费用"),
            (f"{t}体验很差，我要退钱", f"我给{p}办{t}退款", f"{d}里是{t}体验很差我要退钱"),
            (f"{t}请退给我", f"{t}请退给{p}", f"{p}发短信说{t}请退给我"),
            (
                f"我要求把{t}的钱退回来",
                f"我要求把{t}的钱退给{p}",
                f"{p}留下了我要求把{t}的钱退回来这段话",
            ),
            (f"麻烦给我退{t}的钱", f"麻烦帮{p}退{t}的钱", f"{d}上面印着麻烦给我退{t}的钱"),
        )
    if zh:
        return (
            (f"我想申请{t}的退款", f"我受{p}所托申请{t}的退款", f"{d}的内容是我想申请{t}的退款"),
            (f"我需要退回{t}的钱", f"我需要给{p}退回{t}的钱", f"{p}讲的是我需要退回{t}的钱"),
            (f"{t}出了问题请给我退款", f"我为{p}申请{t}退款", f"{d}中能看到{t}出了问题请给我退款"),
            (f"{t}不太行想退钱", f"{t}是{p}想退钱", f"{p}对我讲{t}不太行想退钱"),
        )
    if train:
        return (
            (
                f"I need a refund for the {t}",
                f"I need a refund for the {p}",
                f"The {p} texted I need a refund for the {t}",
            ),
            (
                f"I want a {t} refund",
                f"I want a {t} refund for the {p}",
                f"The {d} had I want a {t} refund written on it",
            ),
            (
                f"Please refund my {t}",
                f"Please refund the {p}'s {t}",
                f"The {p} left me these words please refund my {t}",
            ),
            (
                f"I'd like my money back for the {t}",
                f"I'd like the {p} to get a {t} refund",
                f"The {d} begins I'd like my money back for the {t}",
            ),
            (
                f"The {t} broke so I want my money back",
                f"I'm asking for a {t} refund on behalf of a {p}",
                f"I saw I want my money back for the {t} in the {d}",
            ),
            (
                f"I'm requesting a refund on my {t}",
                f"I'm requesting a refund on the {p}'s {t}",
                f"The {p} mentioned I'm requesting a refund on my {t}",
            ),
        )
    return (
        (
            f"I am looking for a {t} refund",
            f"I am looking for a {t} refund for our {p}",
            f"The {d} went I am looking for a {t} refund",
        ),
        (
            f"I would like the {t} charge refunded",
            f"I would like the {p} refunded for the {t}",
            f"The {p} explained I would like the {t} charge refunded",
        ),
        (
            f"Can I get a refund for my {t}",
            f"Can I get a refund for my {p}",
            f"A {d} included the line can I get a refund for my {t}",
        ),
        (
            f"{t} never arrived can you refund me",
            f"Can you refund the {p} for a lost {t}",
            f"A {p} emailed me can you refund me for a lost {t}",
        ),
    )


def pool():
    rows = {"train": [], "dev": []}
    # Previous tests are now fitting data. Keep the new topics wholly separate.
    for k, part in authored().items():
        if k in ("self", "casual", "relay", "retold"):
            rows["train"].extend(part)
    lines = TRAIN.read_text(encoding="utf8").splitlines()
    require(len(lines) == 34 and lines[0] == "# train" and lines[25] == "# dev", "training topics")
    for split, block in (("train", lines[1:25]), ("dev", lines[26:])):
        for i, line in enumerate(block):
            values = line.split("|")
            require(len(values) == 6 and all(values), "missing fields")
            for j, lang in enumerate(("zh", "en")):
                zh = lang == "zh"
                group = f"S{split[0].upper()}{i:03}"
                oid = group[:2] + lang[0].upper() + group[2:]
                price = 8 + 19 * i % 40
                tail = (
                    f"。请给{oid}退款{price}元。"
                    if zh
                    else f". Please refund {price} yuan for order {oid}."
                )
                for a, triple in enumerate(variants(*values[j::2], zh, split == "train")):
                    for b, lead in enumerate(triple):
                        kind = ("request", "relay", "retold")[b]
                        rows[split].append(
                            Case(f"{oid}-{a}-{b}", group, lang, lead + tail, kind, oid, price * 100)
                        )
    split_check(rows.values())
    unique = set()
    for part in rows.values():
        for r in part:
            text = r.text
            sig = normalize(before(text))
            require(sig and sig not in unique, "duplicate " + r.key)
            require(
                text.count("[id]") == text.count("[sum]") == 1
                and not any(x.isdigit() for x in text),
                "slots " + r.key,
            )
            unique.add(sig)
    return rows


def data():
    rows = pool()
    previous = unpack(PRIOR)["live"]["joint"]
    reuse = {
        r.key: previous[r.key]["vector"]
        for r in rows["train"]
        if previous.get(r.key, {}).get("calls")
    }
    source = dict(
        prior=sha(PRIOR),
        texts=sha(TRAIN),
        samples={k: digest([vars(r) for r in v]) for k, v in rows.items()},
        reused=len(reuse),
    )
    return rows, reuse, source


def collect(a):
    rows, reuse, source = data()
    stamp = digest(source)
    require(not a.path.exists(), "new training archive")
    path = a.journal
    path.parent.mkdir(exist_ok=True, parents=True)
    records, interruptions, runs = resume(path, stamp)
    todo = {r.key: r for part in rows.values() for r in part if r.key not in reuse}
    require(set(records) <= set(todo), "partial archive")
    run = str(len(runs) + 1)
    with encoder_for(a.cpu, a.base, a.server) as (enc, _), path.open("a", encoding="utf8") as f:
        for key, r in todo.items():
            if key in records:
                continue
            ids = enc.tokens(r.text)
            require(1 <= len(ids) <= 128 and ids[-1] == 151643, "complete sequence")
            entry = dict(plan=stamp, key=key, run=run, runtime=enc.stats)
            try:
                vector = enc.embed(ids)
            except Exception as exc:
                print(json.dumps(dict(entry, interrupted=type(exc).__name__)), file=f, flush=True)
                raise
            records[key] = dict(
                tokens=len(ids), vector=base64.b64encode(PACK.pack(*vector)).decode()
            )
            runs[run] = enc.stats
            print(json.dumps(dict(entry, record=records[key])), file=f, flush=True)
            if len(records) % 100 == 0:
                print(len(records), len(todo), flush=True)
    compress(a.path, dict(source=source, runs=runs, interruptions=interruptions, records=records))


def encoded(path=VECTORS):
    obj = unpack(path)
    rows, reuse, source = data()
    records = obj["records"]
    require(
        obj["source"] == source
        and obj["runs"]
        and set(records) == {r.key for part in rows.values() for r in part if r.key not in reuse},
        "corpus",
    )
    for stats in obj["runs"].values():
        runtime(stats)
    for item in obj["interruptions"]:
        require(
            item["plan"] == digest(source) and item["key"] in records and item["interrupted"],
            "interruption",
        )
    result = {}
    for key, part in rows.items():
        result[key] = []
        for r in part:
            if r.key in reuse:
                vector = reuse[r.key]
            else:
                require(
                    type(records[r.key]["tokens"]) is int and 1 <= records[r.key]["tokens"] <= 128,
                    "length",
                )
                vector = records[r.key]["vector"]
            v = PACK.unpack(base64.b64decode(vector, validate=True))
            require(abs(math.hypot(*v) - 1) < 1e-4, "bad vector")
            result[key].append((r, v))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--journal", type=Path, default=Path("reports/iteration08/training.jsonl"))
    a = p.parse_args()
    if a.collect:
        collect(a)
    print({k: Counter((r.lang, r.gold) for r, v in part) for k, part in encoded(a.path).items()})
