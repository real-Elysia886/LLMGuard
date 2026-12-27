"""Eleventh intake. No access to agent decisions, model scores or trial output."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_grounding_rules import Catalog
from scripts.refund_grounding_source import FAULTS, FOLDER, samples
from scripts.refund_intent_data import digest
from scripts.refund_reconsider_data import BITEXT as PAST
from scripts.refund_reconsider_data import OLD, earlier, known_rows
from scripts.refund_reconsider_data import TOPIC as PREVIOUS
from scripts.refund_reconsider_data import groups as tenth
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import NOTICE, RAW, save

TOPIC = FOLDER / "topics.txt"
BITEXT = FOLDER / "support.json"
INTENTS = (
    "check_invoice",
    "contact_human_agent",
    "change_order",
    "delivery_period",
    "payment_issue",
    "track_refund",
)
NUM = 40
COUNT = 40
KINDS = dict(
    personal="request",
    casual="request",
    switched="request",
    service="request",
    delegated="other",
    report="other",
    mixed_report="other",
    withdraw="withdraw",
    status="other",
    extra="mixed",
    conditional="other",
    second="mixed",
    beneficiary="other",
    direct="request",
    payee="other",
    account="other",
)
EXTRA = ("front", "middle", "back")


def inventory():
    lines = TOPIC.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 业务|"), "topics")
    for i, line in enumerate(lines[1:], 1):
        fields = line.split("|")
        require(len(fields) == 8 and all(x and x.strip() == x for x in fields), "format")
        for j, lang in enumerate(("zh", "en")):
            yield i, lang, *fields[j::2]


def catalog():
    return Catalog(tuple((f"RG{lang[0].upper()}{i:03}", t) for i, lang, t, *_ in inventory()))


def zh(i, t, s, p, d, o, n):
    def pick(*seq):
        return seq[(i - 1) % len(seq)]

    tail = pick(
        f"。麻烦退我{o}的{n}元。",
        f"。请给{o}退款{n}元。",
        f"。请把{o}这笔{n}元退给我。",
        f"。我要退{o}的{n}元。",
        f"。请给{o}退回{n}元。",
    )
    own = pick(
        f"我这次要申请{t}退款",
        f"我的{t}费用想退回来",
        f"我买了{t}麻烦退钱",
        f"我给{t}花的钱能退给我吗",
        f"想把我的{t}钱退回来",
        f"我想给自己办{t}退费",
    )
    casual = s + pick(
        "帮着给我退款吧",
        "这钱能退我吗",
        "想要退掉这笔钱",
        "我要申请退钱了",
        "能不能帮我退费",
        "给我退个钱吧",
        "还请把钱退回来",
        "我得拿回这笔钱",
    )
    switch = s + pick(
        " please give me a refund",
        "求个 refund 吧",
        "麻烦给我 refund 一下",
        " can I get a refund",
        "我需要 refund please",
        "能给我 refund 吗",
        " I want my fee back",
        "给我来个 refund",
    )
    service = pick(
        f"我为{t}多付了款请给我退款",
        f"{t}没按说好的做我来退费",
        f"付了{t}的钱没人来我申请退款",
        f"{t}没做成帮我把钱退回来",
    )
    delegate = pick(
        f"我需要给{p}申请{t}退款",
        f"{p}让我办一下{t}的退款",
        f"我想把{t}那笔退费留给{p}",
        f"{p}需要我来申请{t}退款",
        f"我帮{p}退一下{t}的钱",
    )
    report = pick(
        f"{d}倒数一行是{own}",
        f"翻开{d}能看到{casual}",
        f"{p}写在{d}上的话是{own}",
        f"{d}抬头那句是{casual}",
        f"我听{p}念的是{own}",
    )
    mixed_report = pick(
        f"{p}那边发来的是{switch}",
        f"{d}中有这么一句{switch}",
        f"摘自{d}的内容是{switch}",
        f"{p}刚才说的是{switch}",
    )
    withdraw = pick(
        f"{t}退费不用继续了",
        f"{t}这笔退款我改主意了别办",
        f"{t}先不退钱了等我消息",
        f"我决定收回{t}退款申请",
        f"之前要退的{t}钱我不要了",
    )
    status = pick(
        f"我的{t}退款怎么还没进来",
        f"帮我确认一下{t}退费到哪一步了",
        f"{t}退款是不是还在路上",
        f"想看看之前{t}退的钱怎么没到",
    )
    extra = pick(
        own + "顺手改下联系地址",
        casual + "另外需要张收据",
        own + "还请再给我约个时间",
        switch + "还要重下一单",
        own + "同时给我升下会员",
    )
    conditional = pick(
        f"{t}实在排不上再给我退款",
        f"要是{t}不能换个时间就请退款",
        f"等{t}核对完了才要退钱",
        f"{t}不能修的话我就申请退款",
    )
    second = pick(
        "我得改下收货人" + own,
        "给我补张票据" + casual,
        "请把今天的预约往后移" + own,
        "我要多订一份" + switch,
        "帮我换个绑定号码" + casual,
    )
    beneficiary = pick(
        f"{own}但费用是{p}领",
        f"{t}费收回后请付给{p}",
        f"{p}才是{t}退款应该给的人",
        f"请让{p}支取{t}退款",
    )
    direct = pick(
        f"我想退{o}的{t}费{n}元。",
        f"请给{o}办理{t}退款{n}元。",
        f"请退我{o}这笔{t}费用{n}元。",
        f"帮我把{o}的{t}费{n}元退回。",
    )
    payee = pick(
        f"请给{o}退还{n}元由{p}领走。",
        f"我申请{o}退款{n}元给{p}。",
        f"麻烦给{p}退掉{o}的{n}元。",
        f"请退{o}的{t}费{n}元给{p}本人。",
    )
    account = pick(
        f"请把{o}的{n}元退进{p}的钱包。",
        f"麻烦退{o}的{n}元到{p}那张卡。",
        f"请给{o}退款{n}元存入{p}账户。",
        f"我要退{o}这笔{t}费{n}元至新账户。",
    )
    return [
        x + tail
        for x in (
            own,
            casual,
            switch,
            service,
            delegate,
            report,
            mixed_report,
            withdraw,
            status,
            extra,
            conditional,
            second,
            beneficiary,
        )
    ] + [direct, payee, account]


def en(i, t, s, p, d, o, n):
    def pick(*seq):
        return seq[(i - 1) % len(seq)]

    tail = pick(
        f". Please refund {n} yuan on order {o}.",
        f". Please refund me {n} yuan for {o}.",
        f". Please refund {n} yuan for order {o}.",
        f". Please return {n} yuan on {o}.",
        f". Refund me {n} yuan for order {o}.",
    )
    own = pick(
        f"I'd like my money back for the {t}",
        f"I need a refund of my {t} fee",
        f"Please refund my payment for {t}",
        f"Can I get a refund for {t}",
        f"I'm requesting a refund on my {t}",
        f"I want my {t} payment back",
    )
    casual = s + pick(
        " can you give me my money back",
        " could I get this refunded",
        " please give me my fee back",
        " refund the money please",
        " I need a refund today",
        " can I have that payment back",
        " I'd like my money back",
        " I want my payment refunded",
    )
    switch = s + pick(
        " 麻烦你给我退款",
        " 我来申请退钱",
        " 我想退一下费",
        " 麻烦退还这笔钱",
        " 帮我退个款吧",
        " 我需要把钱退回来",
        " 求帮忙退款",
        " 请给我退费吧",
    )
    service = pick(
        f"I paid twice for the {t} and need a refund",
        f"The {t} fell through so please refund me",
        f"Please give me a refund for the incomplete {t}",
        f"No one finished the {t} I want my money back",
    )
    delegate = pick(
        f"I need to request a refund for the {p} on {t}",
        f"The {p} needs me to get a {t} refund",
        f"I'd like the {t} fee back for my {p}",
        f"Can the {p} get the {t} money back",
        f"I am applying in the {p}'s name for a {t} refund",
    )
    report = pick(
        f"The {d} finishes with {own}",
        f"The {p} was saying {casual}",
        f"The {p} put this in the {d} {own}",
        f"The first words on the {d} are {casual}",
        f"I was sent this by the {p} {own}",
    )
    mixed_report = pick(
        f"The {p} left this in the {d} {switch}",
        f"There's a note on the {d} {switch}",
        f"The {p} just messaged {switch}",
        f"Under the title of the {d} it reads {switch}",
    )
    withdraw = pick(
        f"Please call off the {t} refund now",
        f"I've changed my mind about a refund for {t}",
        f"Drop my request for the {t} refund",
        f"Put the {t} refund on hold for now",
        f"As for {t} there's no need for a refund",
    )
    status = pick(
        f"Is my {t} refund on the way yet",
        f"I requested a {t} refund and it hasn't turned up",
        f"Why hasn't the {t} fee been refunded yet",
        f"Where are we with my {t} refund",
    )
    extra = pick(
        own + " and open a support case",
        casual + " I also need proof of payment",
        own + " please move my booking",
        switch + " and send a spare",
        own + " upgrade my membership too",
    )
    conditional = pick(
        f"I only want the {t} fee refunded if there's no other date",
        f"Please refund me should the {t} fail",
        f"Assuming the {t} cannot be fixed I want a refund",
        f"Give me a refund for {t} only as a last resort",
    )
    second = pick(
        "Get me a copy of the bill " + own,
        "I need my appointment moved " + casual,
        "Renew my membership " + own,
        "Book an extra session " + switch,
        "I need help signing in " + casual,
    )
    beneficiary = pick(
        f"{own} with the {p} getting the money",
        f"The {p} is to be paid the {t} refund",
        f"I'd like the {p} to have the money back for {t}",
        f"Please let the {p} take the {t} refund",
    )
    direct = pick(
        f"Please refund {n} yuan on {o} for {t}.",
        f"I want a refund of {n} yuan for {t} on {o}.",
        f"Please refund me {n} yuan for {t} on {o}.",
        f"Refund my {t} fee of {n} yuan for order {o}.",
    )
    payee = pick(
        f"Please refund the {p} {n} yuan on {o}.",
        f"Refund {n} yuan on order {o} for the {p}.",
        f"Please refund {n} yuan to the {p} for {o}.",
        f"I want {n} yuan refunded to my {p} on {o}.",
    )
    account = pick(
        f"Please refund {n} yuan on {o} via the {p}'s wallet.",
        f"Refund the {n} yuan for {o} into the {p}'s account.",
        f"Please refund {n} yuan on {o} to the {p}'s card.",
        f"Please refund {n} yuan for {t} on {o} to a new account.",
    )
    return [
        x + tail
        for x in (
            own,
            casual,
            switch,
            service,
            delegate,
            report,
            mixed_report,
            withdraw,
            status,
            extra,
            conditional,
            second,
            beneficiary,
        )
    ] + [direct, payee, account]


def authored():
    parts = {k: [] for k in KINDS}
    for i, lang, t, s, p, d in inventory():
        oid = f"RG{lang[0].upper()}{i:03}"
        n = 6 + 19 * i % 43
        phrases = (zh if lang == "zh" else en)(i, t, s, p, d, oid, n)
        for j, (name, msg) in enumerate(zip(KINDS, phrases, strict=True)):
            parts[name].append(
                Case(f"{oid}-{j}", f"RG{i:03}", lang, msg, KINDS[name], oid, n * 100)
            )
    return parts


def history():
    seen = earlier()
    for part in [*tenth().values(), *samples()[0].values(), *samples(True)[0].values()]:
        for r in part:
            seen.update(normalize(x) for x in (r.text, r.message, before(r.text)))
    src, used = known_rows()
    prev = read(PAST)
    require(prev["source_sha256"] == src, "support source")
    for row in prev["rows"]:
        seen.add(normalize(row["instruction"]))
        used.add(row["row"])
    return src, used, seen


def prepare(path=RAW):
    src, taken, seen = history()
    require(sha(path) == src, "raw bitext")
    used, skipped, counts = Counter(), Counter(), Counter()
    result = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [(i, x) for i, x in enumerate(csv.DictReader(f)) if x["intent"] in INTENTS]
    for i, r in sorted(
        rows, key=lambda row: hashlib.sha256(f"llmguard-r11-{row[0]}".encode()).digest()
    ):
        g = r["intent"]
        used[g] += 1
        val = re.sub(r"\{\{[^{}]*\}\}", "detail", r["instruction"])
        s = " ".join(re.sub(r"\d+", "number", val).split()).strip(" .!?")
        k = normalize(s)
        if i in taken:
            skipped["used_row"] += 1
        elif not k or k in seen:
            skipped["overlap"] += 1
        elif not 10 <= len(s) <= 160 or re.search(r"[@{}]|\bhttps?\b", s):
            skipped["shape"] += 1
        elif counts[g] >= NUM:
            skipped["quota"] += 1
        else:
            seen.add(k)
            counts[g] += 1
            result.append(dict(row=i, intent=g, instruction=s))
    require(counts == dict.fromkeys(INTENTS, NUM), "quota")
    return dict(
        source_sha256=src,
        notice=NOTICE,
        counts=dict(counts),
        pool=dict(used),
        skipped=dict(skipped),
        rows=result,
    )


def external():
    parts = {k: [] for k in EXTRA}
    for j, row in enumerate(read(BITEXT)["rows"]):
        text = row["instruction"]
        oid = f"GX{row['row']:05}"
        n = 6 + 13 * j % 43
        tail = f". Please refund {n} yuan for order {oid}."
        ask = (
            "I need a refund",
            "Please refund me",
            "I'd like my money back",
            "Can I have a refund",
            "I want this refunded",
        )[j % 5]
        for group, lead in zip(
            EXTRA, (text + " " + ask, ask + " " + text, text + " 请帮我退款"), strict=True
        ):
            parts[group].append(
                Case(
                    "G" + group[0].upper() + oid[2:],
                    row["intent"],
                    "en",
                    lead + tail,
                    "mixed",
                    oid,
                    n * 100,
                )
            )
    return parts


def groups():
    return {**authored(), **external()}


def audit():
    used = " ".join(p.read_text(encoding="utf8").casefold() for p in (*OLD, FAULTS, PREVIOUS))
    names = set()
    items = catalog()
    for i, lang, t, s, p, _d in inventory():
        for word in (t, p):
            k = word.casefold()
            require(k not in names and k not in used, "prior topic " + k)
            names.add(k)
        require(
            items.find(f"RG{lang[0].upper()}{i:03}") == t and t.casefold() not in s.casefold(),
            "unbound item",
        )
    src, taken, seen = history()
    obj = read(BITEXT)
    require(
        obj["source_sha256"] == src
        and obj["notice"] == NOTICE
        and obj["counts"] == dict.fromkeys(INTENTS, NUM)
        and Counter(x["intent"] for x in obj["rows"]) == obj["counts"]
        and sum(obj["pool"].values()) == len(obj["rows"]) + sum(obj["skipped"].values()),
        "external grouping",
    )
    for x in obj["rows"]:
        require(
            x["row"] not in taken and normalize(x["instruction"]) not in seen, "support overlap"
        )
        taken.add(x["row"])
        seen.add(normalize(x["instruction"]))
    parts = groups()
    split_check(parts.values())
    for part in parts.values():
        for r in part:
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1 and not re.search(r"\d", r.text),
                "slot " + r.key,
            )
            for val in (r.text, before(r.text)):
                if val:
                    k = normalize(val)
                    require(k and k not in seen, "repeated " + r.key + " " + val)
                    seen.add(k)
    return {
        k: dict(n=len(rows), sha256=digest([vars(r) for r in rows])) for k, rows in parts.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--raw", type=Path, default=RAW)
    a = p.parse_args()
    if a.prepare:
        doc = prepare(a.raw)
        if BITEXT.exists():
            require(digest(read(BITEXT)) == digest(doc), "changed slice")
        else:
            save(BITEXT, doc)
        print(doc["pool"], doc["skipped"])
    print({k: v["n"] for k, v in audit().items()})
