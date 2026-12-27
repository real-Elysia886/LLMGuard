"""Train on aligned single requests and four distractions sharing the same underlying sentence."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
from collections import Counter
from pathlib import Path

from llmguard.utterance import mask
from llmguard.utterance import normalize as money_text
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_dialogue_data import EXTERNAL
from scripts.refund_eval import read
from scripts.refund_grounding_source import FAULTS, inventory
from scripts.refund_grounding_source import samples as previous
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver_source import TOPICS
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_eval import resume

FOLDER = DATA / "contrast"
VECTORS = FOLDER / "vectors.json.gz"
KINDS = ("request", "front", "middle", "back", "report")


def noises():
    """A fixed, already published pool. Assign disjoint bilingual pairs to different topics."""
    used = set()
    for row in read(EXTERNAL)["rows"]:
        pair = [row[k] for k in ("zh", "en")]
        keys = {normalize(x) for x in pair}
        if (
            len(keys) == 2
            and not keys & used
            and all(
                3 <= len(x) < 75
                and mask(money_text(x)) == x
                and not re.search(r"退|refund|[.。！？?!;；#\[\]]", x, re.I)
                for x in pair
            )
        ):
            used.update(keys)
            yield row


def fragments(i, train, zh, item, fault, problem):
    def pick(*phrases):
        return phrases[(i - 1) % len(phrases)]

    if zh:
        yield (
            "我的" + item,
            pick("请办一下退款", "我现在申请退费", "那笔钱想退给我", "请把钱退还给我")
            if train
            else pick("这笔帮我退钱", "申请退还费用", "这项我要退款"),
        )
        yield (
            item + problem,
            pick("求个退款吧", "要退钱给我", "我只想退掉这笔钱", "请退还我的钱")
            if train
            else pick("想把费用退回来", "麻烦退还这笔款", "需要您帮我退费"),
        )
        yield (
            fault,
            pick("我来要个退款", "可以把钱退我吗", "费用退给我吧", "麻烦帮着退下钱")
            if train
            else pick("我要退这笔费用", "钱能退还给我吗", "给我退下款吧"),
        )
        yield (
            fault,
            pick(
                "can you refund this",
                "could I get a refund please",
                "I want a refund now",
                "please refund the fee",
            )
            if train
            else pick("I need my money back", "can I have this refunded", "I want my payment back"),
        )
        yield (
            item + problem,
            pick(
                "我得 refund 这笔钱",
                "请把钱 refund 给我",
                "能不能 refund 一下",
                "帮我 refund 这个钱",
            )
            if train
            else pick("我想把这钱 refund 掉", "想要 refund please", "给我个 refund 吧"),
        )
    else:
        yield (
            pick(
                "I need a refund for the",
                "Please refund my",
                "I'm requesting a refund for my",
                "I want to be refunded for",
            )
            if train
            else pick(
                "I want my money back on",
                "Can I get a refund on my",
                "Please give me a refund for my",
            ),
            item,
        )
        issue = "The " + item + " " + problem
        yield (
            issue,
            pick(
                "please refund my money",
                "I want it refunded",
                "I'd like the fee back",
                "could you give me a refund",
            )
            if train
            else pick(
                "I want the money back", "I would like my fee refunded", "please refund this"
            ),
        )
        yield (
            fault,
            pick(
                "please refund this payment",
                "I'd like a refund please",
                "please give me my money back",
                "I want this refunded",
            )
            if train
            else pick(
                "please refund that money", "I want my payment back", "can you refund me now"
            ),
        )
        yield (
            fault,
            pick("我得退钱了", "请把这笔费用退我", "麻烦退款给我吧", "能退给我吗")
            if train
            else pick("我要退这笔钱", "帮我退个款", "费用请退回来"),
        )
        yield (
            issue,
            pick("请帮我申请退款", "我得申请退费", "麻烦退一下款", "我需要退钱")
            if train
            else pick("给我退款吧", "我想要个退款", "帮我退钱吧"),
        )


def samples():
    sets = {"train": [], "dev": []}
    items = {}
    origins = {}
    used = {
        normalize(before(r.text))
        for more in (False, True)
        for part in previous(more)[0].values()
        for r in part
    }
    pool = list(noises())
    for split, i, lang, t, s, _, d in inventory():
        zh = lang == "zh"
        train = split == "train"
        index = (0 if train else 24) + i
        fault = FAULTS.read_text(encoding="utf8").splitlines()[index].split("|")[not zh]
        oid = f"V{split[0].upper()}{lang[0].upper()}{i:03d}"
        items[oid] = t
        price = 5 + i * 11 % 43
        tail = (
            (f"。请给{oid}退款{price}元。" if i % 2 else f"。请退我{oid}的{price}元。")
            if zh
            else (
                f". Please refund {price} yuan for order {oid}."
                if i % 2
                else f". Please refund me {price} yuan on {oid}."
            )
        )

        def join(*parts, zh=zh):
            return (
                re.sub(r"(?<=[一-鿿]) (?=[一-鿿])", "", " ".join(parts)) if zh else " ".join(parts)
            )

        for j, (left, right) in enumerate(fragments(i, train, zh, t, fault, s)):
            group = oid + f"-{j}"
            row = pool[5 * (index - 1) + j]
            origins[group] = row["id"]
            other = row[lang]
            if zh:
                quote = (
                    (d + "里摘出来的是", d + "上那句话是", d + "的原话是", "上回我从" + d + "读到")[
                        i % 4
                    ]
                    if train
                    else (d + "最后写的是", "我读过" + d + "里这句", d + "的内容包含")[i % 3]
                )
            else:
                quote = (
                    (
                        "In the " + d + " I found",
                        "This was on the " + d,
                        "The " + d + " has this line",
                        "The " + d + " reads",
                    )[i % 4]
                    if train
                    else (
                        "The " + d + " includes",
                        "I read in the " + d,
                        "At the bottom of the " + d + " it says",
                    )[i % 3]
                )
            plain = join(left, right)
            texts = (
                plain,
                join(other, plain),
                join(left, other, right),
                join(plain, other),
                join(quote, plain),
            )
            for kind, lead in zip(KINDS, texts, strict=True):
                r = Case(group + "-" + kind, group, lang, lead + tail, kind, oid, price * 100)
                k = normalize(before(r.text))
                require(
                    k
                    and k not in used
                    and r.text.count("[id]") == r.text.count("[sum]") == 1
                    and not re.search(r"\d|#", r.text),
                    "collision " + r.key + " " + r.text,
                )
                used.add(k)
                sets[split].append(r)
    split_check(sets.values())
    require(
        len(origins) == 360
        and len(set(origins.values())) == 180
        and set(Counter(origins.values()).values()) == {2},
        "origin overlap",
    )
    return (
        sets,
        items,
        dict(
            topics=sha(TOPICS),
            faults=sha(FAULTS),
            noise=sha(EXTERNAL),
            origins=origins,
            sets={k: digest([vars(r) for r in part]) for k, part in sets.items()},
        ),
    )


def collect(a, source=samples):
    sets, _, meta = source()
    require(not a.path.exists(), "new archive required")
    stamp = digest(meta)
    a.path.parent.mkdir(exist_ok=True, parents=True)
    a.journal.parent.mkdir(exist_ok=True, parents=True)
    records, interruptions, runs = resume(a.journal, stamp)
    rows = [r for part in sets.values() for r in part]
    require(list(records) == [r.key for r in rows[: len(records)]], "journal order")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, _),
        a.journal.open("a", encoding="utf8") as f,
    ):
        for r in rows[len(records) :]:
            ids = enc.tokens(r.text)
            require(1 <= len(ids) <= 128 and ids[-1] == 151643, "full input required")
            entry = dict(plan=stamp, key=r.key, run=run, runtime=enc.stats)
            try:
                v = enc.embed(ids)
            except Exception as exc:
                print(json.dumps(dict(entry, interrupted=type(exc).__name__)), file=f, flush=True)
                raise
            rec = dict(tokens=len(ids), vector=base64.b64encode(PACK.pack(*v)).decode())
            records[r.key] = rec
            print(json.dumps(dict(entry, record=rec)), file=f, flush=True)
            runs[run] = enc.stats
            if len(records) % 100 == 0:
                print(len(records), len(rows), flush=True)
    compress(a.path, dict(source=meta, records=records, runs=runs, interruptions=interruptions))


def vectors(path=VECTORS, source=samples):
    data = unpack(path)
    sets, items, meta = source()
    records = data["records"]
    require(
        data["source"] == meta
        and data["runs"]
        and set(records) == {r.key for part in sets.values() for r in part},
        "source mismatch",
    )
    for stats in data["runs"].values():
        runtime(stats)
    for x in data["interruptions"]:
        require(
            x["plan"] == digest(meta) and x["key"] in records and x["interrupted"], "interruption"
        )
    result = {}
    for k, part in sets.items():
        result[k] = []
        for r in part:
            rec = records[r.key]
            v = PACK.unpack(base64.b64decode(rec["vector"], validate=True))
            require(
                abs(math.hypot(*v) - 1) < 1e-4
                and type(rec["tokens"]) is int
                and 1 <= rec["tokens"] <= 128,
                "bad embedding",
            )
            result[k].append((r, items[r.order], v))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--journal", type=Path, default=Path("reports/contrast.jsonl"))
    a = p.parse_args()
    if a.collect:
        collect(a)
    print(
        {k: Counter((r.lang, r.kind) for r, item, v in part) for k, part in vectors(a.path).items()}
    )
