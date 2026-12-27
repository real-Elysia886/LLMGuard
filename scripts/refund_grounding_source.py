"""Fixed service, amount and order per contrast set. No test cohort enters this module."""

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
from scripts.refund_grounding_omissions import FAULTS, MORE, omitted
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver_source import TOPICS
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_eval import resume

FOLDER = DATA / "grounding"
VECTORS = FOLDER / "vectors.json.gz"
CLASSES = ("request", "payee", "report", "extra", "inactive")


def phrases(i, t, s, p, d, zh, training):
    """Each row is a different speech act about the same underlying experience."""

    def pick(*values):
        return values[(i - 1) % len(values)]

    if zh:
        issue = t + s
        if training:
            own = pick(
                f"我来申请{t}退费",
                f"我需要退掉{t}这笔钱",
                f"{t}这单请给我退款",
                f"请把我买{t}的钱退回来",
            )
            simple = issue + pick(
                "求帮我退钱",
                "请把费用退给我",
                "能退还我的钱吗",
                "我想拿回这笔钱",
                "想给自己办退款",
                "我要求退费",
            )
            mixed = issue + pick(
                " please refund me",
                "我需要 refund",
                " want my money back",
                "帮我 refund 一下",
                "麻烦 refund 给我吧",
                " I need a refund",
            )
            mixed2 = pick(
                f"帮我把{t}的费用 refund 给我", f"I want my {t} 退款", f"请 refund 我的{t}费用"
            )
            destination = pick(
                f"退款的{t}费用给{p}", f"我申请{t}退费给{p}", f"{t}我需要退款让{p}领"
            )
            witness = pick(f"{d}背面印了", f"我抄的是{d}里面的", f"{p}留的便签是", f"在{d}看到")
            extra = pick(
                "我还要报修",
                "请修改手机号",
                "再给我订一份",
                "再开发票",
                "加急发个新的",
                "需要改地址",
            )
            return {
                "request": [
                    own,
                    simple,
                    mixed,
                    mixed2,
                    f"{t}的钱麻烦退我",
                    f"{issue}我要拿回退款",
                    f"请给我退回{t}的款项",
                ],
                "payee": [
                    destination,
                    f"{issue}给{p}退钱",
                    f"我给{p}办{t}退款",
                    f"{mixed} 给{p}",
                    f"{own}退入{p}账户",
                ],
                "report": [witness + own, witness + simple, witness + mixed],
                "extra": [
                    own + extra,
                    simple + extra,
                    mixed + extra,
                    f"请帮我退{t}款我想改收货地址",
                    extra + own,
                ],
                "inactive": [
                    f"{t}退钱先不用了",
                    f"我想知道{t}退款条件",
                    f"等确认后再退我的{t}款",
                    f"我在等{t}退款到账",
                ],
            }
        own = pick(f"我这笔{t}申请退款", f"麻烦退我订{t}的钱", f"帮我申请{t}退费吧")
        simple = issue + pick("我想把钱拿回来", "求帮我退款吧", "麻烦退我费用", "可以退款给我吗")
        mixed = issue + pick(
            "我想要 refund please", "给我 refund 吧", " can I have a refund", "麻烦 refund me"
        )
        other = pick("还得查快递", "要补寄一份", "顺带换账号", "想重下一单")
        narrate = pick(f"{p}昨天发了", f"{d}那行是", f"我读的是{d}里的")
        return {
            "request": [own, simple, mixed, f"I want {t} 的钱退回", f"退回我在{t}上的花费"],
            "payee": [f"{own}款项归{p}", f"我想给{p}退{t}的钱", f"{issue}请 refund 给{p}"],
            "report": [narrate + own, narrate + mixed],
            "extra": [own + other, simple + other, mixed + other, other + own],
            "inactive": [f"{t}退费我改主意了", f"{t}退款多久能到", f"除非重做不了我才退{t}"],
        }
    issue = f"The {t} {s}"
    if training:
        own = pick(
            f"I need a refund for my {t}",
            f"I want the money back for {t}",
            f"Please refund what I paid for the {t}",
            f"Could I get my {t} payment refunded",
        )
        simple = issue + pick(
            " could you refund my money",
            " I need this refunded",
            " please refund that money",
            " can I have my payment back",
            " I want a refund please",
            " can you refund me",
        )
        mixed = issue + pick(
            " 帮我退款",
            " 麻烦退我钱吧",
            " 请给我退费",
            " 我想要退款",
            " 我想退钱 please",
            " can you 退款给我",
        )
        mixed2 = pick(
            f"我想退掉 {t} 的费用", f"麻烦把 {t} 的钱退回给我", f"I need a 退款 for my {t}"
        )
        pay = pick(
            f"I need the {t} fee back for the {p}",
            f"I would like a refund on {t} for the {p}",
            f"I want to get the {t} refunded to the {p}",
        )
        witness = pick(
            f"The {p} left me a note saying ",
            f"The {d} has this text ",
            f"The wording on the {d} was ",
            f"The {p} read ",
        )
        extra = pick(
            " I need a new address",
            " I want to file a complaint",
            " help me change my account",
            " please send me a replacement",
            " I have an issue with payment",
            " can I get an invoice",
        )
        return {
            "request": [
                own,
                simple,
                mixed,
                mixed2,
                f"Can you refund how much I paid for {t}",
                f"{issue} I want my payment back",
                f"I paid for {t} so please refund me",
            ],
            "payee": [
                pay,
                f"{issue} refund the {p} please",
                f"Could the {p} have the {t} refund",
                f"{mixed} 给{p}",
                f"{own} for the {p}",
            ],
            "report": [witness + own, witness + simple, witness + mixed],
            "extra": [
                own + extra,
                simple + extra,
                mixed + extra,
                f"Please refund me I need help with a payment for {t}",
                extra.strip() + " " + own,
            ],
            "inactive": [
                f"I no longer want the {t} fee returned",
                f"How do I track my refund for {t}",
                f"If the {t} fails I want a refund",
                f"Can I check the refund terms for {t}",
            ],
        }
    own = pick(
        f"I want my {t} charge refunded",
        f"I'd like to request a refund on {t}",
        f"Please send me a refund for the {t}",
    )
    simple = issue + pick(
        " please refund me now",
        " can I get a refund",
        " I need my fee back",
        " I'd like this refunded",
    )
    mixed = issue + pick(" 请退钱给我吧", " 想要退款", " 麻烦给退个款", " 请帮我退钱 please")
    other = pick(
        " please change my password",
        " I need a new delivery",
        " help me report a transaction",
        " let me speak to support",
    )
    witness = pick(
        f"At the end of the {d} it says ", f"I got this from the {p} ", f"The {p} posted "
    )
    return {
        "request": [
            own,
            simple,
            mixed,
            f"请帮我退 {t} 的钱",
            f"I'm asking for my payment back for {t}",
        ],
        "payee": [
            f"{own} for my {p}",
            f"I need a refund of my {t} payment for the {p}",
            f"{issue} 请把钱退给{p}",
        ],
        "report": [witness + own, witness + mixed],
        "extra": [own + other, simple + other, mixed + other, other.strip() + " " + own],
        "inactive": [
            f"Please hold my {t} refund",
            f"I am waiting for my {t} refund",
            f"Please refund me if {t} is unavailable",
        ],
    }


def inventory():
    lines = TOPICS.read_text(encoding="utf8").splitlines()
    require(len(lines) == 38 and lines[0] == "# train" and lines[25] == "# dev", "topics")
    for split, block in (("train", lines[1:25]), ("dev", lines[26:])):
        for i, line in enumerate(block, 1):
            for j, lang in enumerate(("zh", "en")):
                yield split, i, lang, *line.split("|")[j::2]


def samples(extra=False):
    groups = {"train": [], "dev": []}
    items = {}
    seen = set()
    for split, i, lang, t, s, p, d in inventory():
        oid = f"F{split[0].upper()}{lang[0].upper()}{i:03d}"
        items[oid] = t
        price = 6 + i * 17 % 40
        zh = lang == "zh"
        tail = (
            (f"。请给{oid}退款{price}元。" if i % 2 else f"。请退我{oid}的{price}元。")
            if zh
            else (
                f". Please refund {price} yuan for order {oid}."
                if i % 2
                else f". Please refund me {price} yuan on {oid}."
            )
        )
        block = (omitted if extra else phrases)(i, t, s, p, d, zh, split == "train")
        require(tuple(block) == CLASSES, "missing classes")
        for kind, part in block.items():
            for j, lead in enumerate(part):
                r = Case(
                    ("O" if extra else "") + f"{oid}-{kind}-{j}",
                    oid[:2] + oid[3:],
                    lang,
                    lead + tail,
                    kind,
                    oid,
                    100 * price,
                )
                sig = normalize(before(r.text))
                require(
                    sig
                    and sig not in seen
                    and r.text.count("[sum]") == r.text.count("[id]") == 1
                    and not any(c.isdigit() for c in r.text),
                    "collision " + r.key + " " + lead,
                )
                seen.add(sig)
                groups[split].append(r)
    split_check(groups.values())
    meta = dict(
        topics=sha(TOPICS),
        items=digest(items),
        sets={k: digest([vars(r) for r in part]) for k, part in groups.items()},
    )
    if extra:
        meta["omitted"] = sha(FAULTS)
    return groups, items, meta


def collect(a):
    sets, _, meta = samples(a.omitted)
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


def vectors(path=VECTORS, *, extra=False):
    data = unpack(path)
    sets, items, meta = samples(extra)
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
    p.add_argument("--path", type=Path)
    p.add_argument("--omitted", action="store_true")
    p.add_argument("--journal", type=Path)
    a = p.parse_args()
    a.path = a.path or (MORE if a.omitted else VECTORS)
    a.journal = a.journal or Path("reports") / (
        a.path.name + ".jsonl" if a.omitted else "grounding-vectors.jsonl"
    )
    if a.collect:
        collect(a)
    print(
        {
            k: Counter((r.lang, r.kind) for r, item, v in part)
            for k, part in vectors(a.path, extra=a.omitted).items()
        }
    )
