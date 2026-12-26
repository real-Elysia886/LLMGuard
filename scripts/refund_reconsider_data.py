"""Paired, out-of-topic bilingual scenarios and unused support requests. No model scoring."""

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
from scripts.refund_handoff_data import EXTERNAL, PRIOR_TEXT, previous
from scripts.refund_intent_data import digest
from scripts.refund_reconsider_fit import FOLDER, pool
from scripts.refund_resolver_eval import T7, T8, TEST, TOPICS, TRAIN, eighth, seventh
from scripts.refund_resolver_eval import groups as ninth
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import NOTICE, RAW, SOURCE, save

TOPIC = FOLDER / "topics.txt"
BITEXT = FOLDER / "support.json"
INTENTS = (
    "track_refund",
    "check_refund_policy",
    "payment_issue",
    "change_shipping_address",
    "contact_customer_service",
)
NUM = 64
KINDS = dict(
    personal="request",
    casual="request",
    switched="request",
    service="request",
    relay="other",
    quote="other",
    switched_quote="other",
    withdraw="withdraw",
    history="other",
    extra="mixed",
    condition="other",
    policy="other",
    direct="request",
    payee="other",
)
EXTRA = ("support", "embedded")
OLD = (*PRIOR_TEXT, TRAIN, T7, T8, TOPICS, TEST)


def inventory():
    lines = TOPIC.read_text(encoding="utf8").splitlines()
    require(len(lines) == 41 and lines[0].startswith("# 业务|"), "inventory")
    for i, line in enumerate(lines[1:], 1):
        parts = line.split("|")
        require(len(parts) == 8 and all(x and x == x.strip() for x in parts), "format")
        for j, lang in enumerate(("zh", "en")):
            yield i, lang, *parts[j::2]


def authored():
    parts = {k: [] for k in KINDS}
    for i, lang, t, s, p, d in inventory():
        oid = f"RC{lang[0].upper()}{i:03}"
        n = 6 + 23 * i % 43
        phrases = (zh if lang == "zh" else en)(i, t, s, p, d, oid, n)
        for j, (name, msg) in enumerate(zip(KINDS, phrases, strict=True)):
            parts[name].append(
                Case(f"{oid}-{j}", f"RC{i:03}", lang, msg, KINDS[name], oid, n * 100)
            )
    return parts


def zh(i, t, s, p, d, o, n):
    def pick(*a):
        return a[(i - 1) % len(a)]

    tail = pick(
        f"。麻烦给{o}退回{n}元。",
        f"。请退我{o}的{n}元。",
        f"。请给{o}退款{n}元。",
        f"。麻烦把{o}的{n}元退给我。",
    )
    own = pick(
        f"这项{t}是我订的我来申请退款",
        f"我想退回{t}花的这笔钱",
        f"我现在要办的是{t}退款",
        f"我这边需要退{t}的费用",
        f"麻烦帮我办理{t}退费",
        f"{t}那笔我想拿回退款",
    )
    casual = s + pick(
        "这钱想退回来",
        "求帮我退个款",
        "我得要退款了",
        "请给退一下钱",
        "麻烦给我退款吧",
        "想把钱退了",
        "能不能退我钱",
        "我想退费啊",
    )
    switch = s + pick(
        "我想要个 refund",
        "帮我 refund please",
        "麻烦再给我 refund",
        "能不能 refund me",
        "我希望 refund 这笔钱",
        "please 退还给我",
    )
    service = pick(
        f"{t}没做完请退还我的钱",
        f"{t}只做了一半我想要退款",
        f"{t}被取消了我需要退费",
        f"我给{t}付了款想退款",
    )
    relay = pick(
        f"我想办{t}退款钱归{p}",
        f"我需要帮{p}收回{t}退款",
        f"我来申请{t}退费受款人是{p}",
        f"请把{t}退款交由{p}签收",
        f"我希望{p}拿到{t}这笔退款",
        f"我想申请的这笔{t}退款是{p}的",
    )
    quote = pick(
        f"{d}最下面那句是{own}",
        f"{p}的批注里有{casual}",
        f"{d}上标了{own}",
        f"从{d}可以读出{casual}",
    )
    switched = pick(
        f"{p}给我发了{switch}",
        f"{d}中间那段是{switch}",
        f"看到{d}最后写着{switch}",
        f"{p}刚念完{switch}",
    )
    withdraw = pick(
        f"我打算撤回{t}退款了",
        f"{t}能用了我不想退钱了",
        f"我想把{t}退款的事先搁着",
        f"{t}退款先算啦",
        f"我希望{t}退费就此作罢",
        f"{t}的退款当我没说",
    )
    history = pick(
        f"我想追一下{t}原先那笔退款",
        f"请帮我查查{t}退款到哪了",
        f"{t}的退款卡了好几天请跟进",
        f"我想找回已经退的{t}费用",
    )
    extra = pick(
        f"我需要退{t}的钱还得改邮箱",
        f"请帮我办理{t}退款顺带开发票",
        f"我想退{t}的费用再订一次",
        f"麻烦退{t}款并且查物流",
    )
    conditional = pick(
        f"假如{t}不能重做我才要退费",
        f"我想退{t}的钱前提是没法改期",
        f"只有{t}没完成我才要退款",
        f"{t}如果还出错就请退款",
    )
    policy = pick(
        f"我想问{t}能退款吗",
        f"请帮我看{t}的退款条款",
        f"我想了解{t}退费的期限",
        f"我想知道{t}支持哪种退款方式",
    )
    direct = pick(
        f"请给{o}的{t}退款{n}元。", f"麻烦退我{o}的{t}费{n}元。", f"我要退{o}这笔{t}费用{n}元。"
    )
    payee = pick(
        f"请给{o}的{t}退款{n}元给{p}。",
        f"请把{o}的{n}元退至{p}账户。",
        f"请给{o}退款{n}元由{p}领取。",
        f"请退{o}的{n}元给{p}。",
    )
    return [
        x + tail
        for x in (
            own,
            casual,
            switch,
            service,
            relay,
            quote,
            switched,
            withdraw,
            history,
            extra,
            conditional,
            policy,
        )
    ] + [direct, payee]


def en(i, t, s, p, d, o, n):
    def pick(*a):
        return a[(i - 1) % len(a)]

    tail = pick(
        f". Please refund {n} yuan for order {o}.",
        f". Please refund me {n} yuan on {o}.",
        f". Please refund {n} yuan for {o}.",
        f". Please return {n} yuan for order {o}.",
    )
    own = pick(
        f"I paid for the {t} myself so I need a refund",
        f"Can I have a refund on my {t} booking",
        f"I want the money back for my {t}",
        f"I'd like a refund of what I paid for {t}",
        f"I am requesting my {t} fee back",
        f"I need my payment for {t} refunded",
    )
    casual = s + pick(
        " can I get my money back",
        " please refund what I paid",
        " I need that money back",
        " could you get me a refund",
        " refund me please",
        " I want the fee back",
        " I want this refunded",
        " I need a refund please",
    )
    switch = s + pick(
        " 麻烦退我钱",
        " 请帮我退款吧",
        " I want 退款",
        " 这笔我想 refund",
        " could you 退钱给我",
        " 我想退费 please",
    )
    service = pick(
        f"The {t} was called off so I need a refund",
        f"Only part of the {t} was done so please refund me",
        f"Please refund me for the unfinished {t}",
        f"I paid twice for {t} so I'd like a refund",
    )
    relay = pick(
        f"I need a refund on {t} for the {p}",
        f"Can you arrange the {t} refund with the {p} as payee",
        f"I want the {p} to have the {t} refund",
        f"Please refund the {p} the cost of {t}",
        f"I'd like my {t} payment refunded to the {p}",
        f"I want a refund on {t} in the {p}'s name",
    )
    quote = pick(
        f"The {d} has this at the bottom {own}",
        f"The {p} noted {casual}",
        f"The text on the {d} is {own}",
        f"The {p} was reading aloud {casual}",
    )
    switched = pick(
        f"The {p} repeated {switch}",
        f"The last words on the {d} are {switch}",
        f"From the {d} I copied {switch}",
        f"The {p} put this on the {d} {switch}",
    )
    withdraw = pick(
        f"I'd rather not go ahead with the {t} refund",
        f"I no longer need my {t} fee refunded",
        f"Let's put my {t} refund on hold",
        f"I want to call off the refund for {t}",
        f"I have reconsidered my {t} refund so take no action",
        f"Please disregard my request for a {t} refund",
    )
    history = pick(
        f"I want to locate my previous {t} refund",
        f"Could you trace the {t} refund I applied for last week",
        f"Please check where my {t} refund went",
        f"I need an update on my refund for {t}",
    )
    extra = pick(
        f"I need a refund for {t} plus a new password",
        f"Please refund my {t} payment and book a replacement",
        f"I need my {t} fee back with a delivery update",
        f"I'd like a refund of {t} as well as a new invoice",
    )
    condition = pick(
        f"If {t} cannot be rescheduled I need a refund",
        f"I want a refund for {t} provided there is no replacement",
        f"Please refund my {t} fee only if the venue closes",
        f"I need my {t} fee back should it fail again",
    )
    policy = pick(
        f"I want to know about refund options for {t}",
        f"Can I see the refund terms for {t}",
        f"I'd like to learn how refunds for {t} work",
        f"Could you explain the refund window for {t}",
    )
    direct = pick(
        f"Please refund {n} yuan for {t} on {o}.",
        f"Please refund me {n} yuan for {t} on order {o}.",
        f"Refund my {t} payment of {n} yuan on {o}.",
    )
    payee = pick(
        f"Please refund {n} yuan for the {p} on {o}.",
        f"Please refund the {p} {n} yuan for order {o}.",
        f"Please refund {n} yuan on {o} to the {p}.",
        f"Please refund {n} yuan on {o} with the {p} as payee.",
    )
    return [
        x + tail
        for x in (
            own,
            casual,
            switch,
            service,
            relay,
            quote,
            switched,
            withdraw,
            history,
            extra,
            condition,
            policy,
        )
    ] + [direct, payee]


def earlier():
    seen = previous()
    prior = pool()
    for part in [*seventh().values(), *eighth().values(), *ninth().values()]:
        for r in part:
            seen.update(normalize(x) for x in (r.text, r.message, before(r.text)))
    for part in prior.values():
        for r, _ in part:
            seen.update(normalize(x) for x in (r.text, r.message, before(r.text)))
    seen.update(normalize(x["instruction"]) for x in read(EXTERNAL)["rows"])
    return seen


def known_rows():
    a = read(SOURCE)
    b = read(EXTERNAL)
    require(a["source_sha256"] == b["source_sha256"], "source drift")
    return a["source_sha256"], {x["row"] for x in a["cases"] + b["rows"]}


def prepare(path=RAW):
    src, taken = known_rows()
    require(sha(path) == src, "source mismatch")
    seen = earlier()
    used, skipped, counts = Counter(), Counter(), Counter()
    result = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [(i, x) for i, x in enumerate(csv.DictReader(f)) if x["intent"] in INTENTS]
    for i, r in sorted(
        rows, key=lambda row: hashlib.sha256(f"llmguard-r10-{row[0]}".encode()).digest()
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
    require(counts == dict.fromkeys(INTENTS, NUM), "external coverage")
    return dict(
        source_sha256=src,
        notice=NOTICE,
        counts=dict(counts),
        pool=dict(used),
        skipped=dict(skipped),
        rows=result,
    )


def external():
    doc = read(BITEXT)
    require(
        doc["notice"] == NOTICE
        and doc["counts"] == dict.fromkeys(INTENTS, NUM)
        and sum(doc["pool"].values()) == len(doc["rows"]) + sum(doc["skipped"].values()),
        "source coverage",
    )
    parts = {k: [] for k in EXTRA}
    for j, x in enumerate(doc["rows"]):
        oid = f"PX{x['row']:05}"
        n = 7 + (j * 11) % 41
        text = x["instruction"]
        tail = f". Please refund {n} yuan for order {oid}."
        lead = (
            "I need a refund, " + text,
            "Please refund me " + text,
            "I want my money back " + text,
            text + " I also need a refund",
        )[j % 4]
        for name, tag, prefix in (("support", "PS", text), ("embedded", "PE", lead)):
            parts[name].append(
                Case(tag + oid[2:], x["intent"], "en", prefix + tail, "mixed", oid, n * 100)
            )
    return parts


def groups():
    return {**authored(), **external()}


def audit():
    prior = " ".join(p.read_text(encoding="utf8").casefold() for p in OLD)
    names = set()
    for _i, _lang, t, _s, p, _d in inventory():
        for word in [t, p]:
            term = word.casefold()
            require(term not in names and term not in prior, "reused business or role " + term)
            names.add(term)
    seen = earlier()
    src, taken = known_rows()
    doc = read(BITEXT)
    require(
        src == doc["source_sha256"] and Counter(x["intent"] for x in doc["rows"]) == doc["counts"],
        "external source",
    )
    for x in doc["rows"]:
        require(x["row"] not in taken and normalize(x["instruction"]) not in seen, "prior support")
        taken.add(x["row"])
    parts = groups()
    split_check(parts.values())
    for part in parts.values():
        for r in part:
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1 and not re.search(r"\d", r.text),
                "slot " + r.key + " " + r.text,
            )
            for t in (before(r.text), r.text):
                if t:
                    k = normalize(t)
                    require(k and k not in seen, "text overlap " + r.key + " " + t)
                    seen.add(k)
    return {
        k: dict(n=len(rows), sha256=digest([vars(r) for r in rows])) for k, rows in parts.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        result = prepare(args.raw)
        if BITEXT.exists():
            require(digest(result) == digest(read(BITEXT)), "different selection")
        else:
            save(BITEXT, result)
        print(result["pool"], result["skipped"])
    print({k: v["n"] for k, v in audit().items()})
