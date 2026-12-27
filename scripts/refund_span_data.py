"""Unseen bilingual service pairs and external controls. This module never reads predictions."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment_data import normalize
from scripts.refund_contrast_data import FAULTS, LAST, LENGTHS, OLD, PREVIOUS
from scripts.refund_contrast_data import TOPIC as PRIOR
from scripts.refund_eval import read
from scripts.refund_grounding_rules import Catalog
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_span_external import (
    BITEXT_GROUPS,
    ORIGINAL,
    PARALLEL,
    POSITIONS,
    RAW,
    SUPPORT,
    external,
    prepare,
    verify,
)
from scripts.refund_span_source import FOLDER
from scripts.refund_transfer_data import save

COUNT = 48
TOPIC = FOLDER / "topics.txt"
NATURAL = ("natural", "following", "ownership")
POSITIVES = (*NATURAL, "casual", "switched", "direct", "personal", "named_issue")
PAIRS = {
    "natural": (
        "prepend",
        "append",
        "infix",
        "noun",
        "redirect",
        "condition",
        "quoted",
        "withdraw",
    ),
    "casual": ("joined_first", "joined_last"),
    "following": ("trailing",),
}
KINDS = {
    **dict.fromkeys(POSITIVES, "request"),
    **dict.fromkeys(
        ("prepend", "append", "infix", "noun", "joined_first", "joined_last", "trailing"), "mixed"
    ),
    **dict.fromkeys(
        ("redirect", "delegated", "condition", "quoted", "status", "reported", "correction"),
        "other",
    ),
    "withdraw": "withdraw",
    "earlier_stop": "withdraw",
}


def inventory():
    rows = TOPIC.read_text(encoding="utf8").splitlines()
    require(len(rows) == COUNT + 1 and rows[0].startswith("# 业务|"), "inventory")
    for i, line in enumerate(rows[1:], 1):
        items = line.split("|")
        require(len(items) == 10 and all(x == x.strip() and x for x in items), "fields")
        for j, lang in enumerate(("zh", "en")):
            yield i, lang, *items[j::2]


def code(i, lang):
    return f"SP{lang[0].upper()}{i:03d}"


def catalog():
    return Catalog(tuple((code(i, lang), t) for i, lang, t, *_ in inventory()))


def prompts(i, lang, t, f, x, p, noun, o, n):
    def pick(*values):
        return values[(i - 1) % len(values)]

    if lang == "zh":
        pay = pick(
            f"请帮我退回{o}的{n}元。",
            f"我想拿回{o}这笔{n}元。",
            f"请退还我订单{o}的{n}元。",
            f"能不能把{o}的{n}元退给我？",
            f"麻烦把{o}这单的{n}元退我吧。",
            f"请给{o}退我{n}元。",
            f"帮我把{o}的{n}元原路退回来吧。",
            f"我要申请{o}退款{n}元。",
        )
        owner = pick(
            f"这笔{t}是我买的，{f}，麻烦退我{o}这{n}元。",
            f"订单{o}是我的，{f}，帮我把{n}元退回来。",
            f"{f}。我订了{t}，请退回{o}的{n}元给我。",
            f"我付了{t}的钱。{f}。请把{o}的{n}元退我。",
            f"我买的{t}，{f}。请退还我{o}的{n}元。",
            f"订单{o}是我买的，{f}。希望退我{n}元。",
        )
        tail = pick(
            f"。请给{o}退款{n}元。",
            f"。请把{o}的{n}元退给我。",
            f"。请退回{o}这笔{n}元。",
            f"。麻烦给{o}退我{n}元。",
        )
        right = pick(
            "我就想拿回钱",
            "钱退我行吗",
            "麻烦帮我办个退款",
            "想要回这笔钱啊",
            "可以请你给我退款吗",
            "我决定要退钱",
            "帮我退个费吧",
            "我需要把费用退回来",
        )
        mix = pick(
            " can you give me my fee back",
            " I want a refund now",
            " please refund my payment",
            " I need my money back please",
            " 想要 refund 啊",
            " could I get a refund",
        )
        own = pick(
            f"我要求退回{t}的费用",
            f"这份{t}的钱我要拿回来",
            f"我想退我买的{t}的钱",
            f"这笔{t}费我希望退给我",
            f"帮我把{t}的费用退回来吧",
            f"{t}的费用麻烦退给我",
        )
        single = pick(
            f"请给{o}退{t}费{n}元。",
            f"请退回{o}的{t}费用{n}元。",
            f"请给{o}的{t}退款{n}元。",
            f"我想把订单{o}里{t}的{n}元退回来。",
            f"请把{o}的{t}款{n}元退给我。",
            f"请退我{o}的{t}钱{n}元。",
        )
        named = pick(
            f"我的{t}完全没做好我想退款",
            f"{t}太差了我要申请退费",
            f"{t}根本没用麻烦退钱",
            f"这次{t}没弄完我想要回钱",
            f"我订的{t}出错了我要退款",
            f"{t}出了问题。帮我退钱吧",
        )
        sep = pick("，", "。", "，", "！")
        normal = f + sep + pay
        after = pay + f + "。"
        informal = f + right + tail
        stop = pick(
            "我再想想，先别退这一单。",
            "等等，不退了。",
            "撤掉申请吧，我还是留着。",
            "当我没提，不用办理了。",
        )
        return dict(
            natural=normal,
            following=after,
            ownership=owner,
            casual=informal,
            switched=f + mix + tail,
            direct=single,
            personal=own + tail,
            named_issue=named + tail,
            prepend=x + "。" + normal,
            append=normal + x + "。",
            infix=f + x + sep + pay,
            noun=noun + normal,
            joined_first=x + informal,
            joined_last=f + right + x + tail,
            trailing=after + x + "。",
            redirect=normal + f"这次的钱请交给{p}。",
            delegated=f"{p}托我来办{t}的退款" + tail,
            condition=normal + f"只有{p}同意了才退。",
            quoted=f"收集到{p}的原话是“" + normal + "”",
            status=f"我之前为{t}申请的{o}那笔{n}元退款现在走到哪一步了？",
            reported=f"{p}填在表格里的是" + own + tail,
            correction=normal + f"前面金额写错了，应该退{n + 1}元。",
            withdraw=normal + stop,
            earlier_stop=stop + f"下面这段是昨天发的。{after}",
        )
    pay = pick(
        f"Please refund my {n} yuan for order {o}.",
        f"I want my {n} yuan back on {o}.",
        f"Please give me a refund of {n} yuan on order {o}.",
        f"Can you refund the {n} yuan I paid for {o}?",
        f"I need a refund of {n} yuan for {o} please.",
        f"Can I get my {n} yuan back for order {o}?",
        f"Could you refund me {n} yuan on {o}?",
        f"Please refund me {n} yuan for {o}.",
    )
    owner = pick(
        f"Order {o} is mine. {f}. I want a refund of {n} yuan.",
        f"I booked the {t}. {f}. Refund my {n} yuan for order {o} please.",
        f"{f}. I paid for the {t}. Please refund {n} yuan for {o}.",
        f"I placed order {o}. {f}, so I'd like my {n} yuan back.",
        f"My order {o}, the {t}, was paid in full. {f}. Please refund me {n} yuan.",
        f"For the {t} on order {o}, please refund me {n} yuan. {f}.",
    )
    tail = pick(
        f". Please refund {n} yuan for order {o}.",
        f". Refund {n} yuan on {o}.",
        f". Please refund me {n} yuan on order {o}.",
        f". Please return {n} yuan on {o}.",
    )
    right = pick(
        "I need this money refunded",
        "can you give me a refund please",
        "please return my fee",
        "I'd like the payment back",
        "give me my money back please",
        "I want my fee refunded",
        "could I have the money back",
        "I really need my money back",
    )
    mix = pick(
        " 麻烦把这钱退回来",
        " 我就想退款",
        " 请退还我费用",
        " 能退我钱吗",
        " 麻烦办一下退款",
        " 我需要退回费用",
    )
    own = pick(
        f"I want the money for my {t} back",
        f"I need a refund of the {t} fee",
        f"I'd like the {t} cost refunded",
        f"Please return my {t} payment",
        f"Could you refund me for the {t}",
        f"I am requesting my money back on the {t}",
    )
    single = pick(
        f"Please refund the {t} payment of {n} yuan for order {o}.",
        f"Refund me {n} yuan for my {t} on {o}.",
        f"Please refund the {t} fee of {n} yuan on {o}.",
        f"Please refund {n} yuan for the {t} on order {o}.",
        f"I'd like a refund of {n} yuan on {o} for the {t}.",
        f"Can you refund me the {n} yuan for {t} on order {o}?",
    )
    named = pick(
        f"My {t} was a disaster I need a refund",
        f"The {t} wasn't finished please refund me",
        f"The {t} was no good I want my money back",
        f"My {t} went badly I need the fee back",
        f"The {t} was faulty please return the payment",
        f"The {t} was never completed. I'd like a refund",
    )
    sep = pick(". ", ", ", ". ", "! ")
    request = pay[:1].lower() + pay[1:] if sep == ", " and not pay.startswith("I") else pay
    normal = f + sep + request
    after = pay + " " + f + "."
    informal = f + " " + right + tail
    stop = pick(
        "Hold on, I no longer need a refund.",
        "Forget the refund, I will keep it.",
        "On second thought please stop the request.",
        "Wait, take that back.",
    )
    return dict(
        natural=normal,
        following=after,
        ownership=owner,
        casual=informal,
        switched=f + mix + tail,
        direct=single,
        personal=own + tail,
        named_issue=named + tail,
        prepend=x.capitalize() + ". " + normal,
        append=normal + " " + x.capitalize() + ".",
        infix=f + " " + x + sep + request,
        noun=noun + " " + normal,
        joined_first=x + " " + informal,
        joined_last=f + " " + right + " " + x + tail,
        trailing=after + " " + x.capitalize() + ".",
        redirect=normal + f" The money should go to the {p}.",
        delegated=f"The {p} asked me to apply for a refund on the {t}" + tail,
        condition=normal + f" Only do this if the {p} agrees.",
        quoted=f"These are the exact words of the {p}: “" + normal + "”",
        status=f"How far along is the {n} yuan refund for the {t} on my order {o}?",
        reported=f"The {p} filled in the form with " + own + tail,
        correction=normal + f" I gave the wrong amount, it should be {n + 1} yuan.",
        withdraw=normal + " " + stop,
        earlier_stop=stop + " Here is yesterday's message. " + after,
    )


def authored():
    blocks = {k: [] for k in KINDS}
    for i, lang, t, f, x, p, noun in inventory():
        o = code(i, lang)
        n = 9 + i * 13 % 37
        bodies = prompts(i, lang, t, f, x, p, noun, o, n)
        require(tuple(bodies) == tuple(KINDS), "case order")
        for j, (k, m) in enumerate(bodies.items()):
            blocks[k].append(Case(f"{o}-{j}", f"SP{i:03}", lang, m, KINDS[k], o, 100 * n))
    return blocks


def groups():
    return {**authored(), **external()}


def audit():
    past = " ".join(
        p.read_text(encoding="utf8").casefold()
        for p in (*OLD, PREVIOUS, LAST, PRIOR, FAULTS, LENGTHS)
    )
    names = set()
    mapping = catalog()
    used = verify()
    for i, lang, t, f, x, p, _ in inventory():
        require(mapping.find(code(i, lang)) == t and t.casefold() not in f.casefold(), "catalog")
        for v in (t, f, x, p):
            require(
                v.casefold() not in past and v.casefold() not in names and normalize(v) not in used,
                "older expression " + v,
            )
            names.add(v.casefold())
    blocks = groups()
    split_check(blocks.values())
    require(tuple(blocks) == (*KINDS, *POSITIONS, *BITEXT_GROUPS), "coverage")
    for k, rows in blocks.items():
        for r in rows:
            if k == "bitext_original":
                require(
                    r.text == r.message and r.order not in r.message and normalize(r.text) in used,
                    "unbound original",
                )
                continue
            sig = normalize(r.text)
            require(sig and sig not in used, "duplicate " + k + " " + r.key + " " + r.text)
            used.add(sig)
            require(
                r.text.count("[id]") == 1
                and r.text.count("[sum]") == 1 + int(k == "correction") + r.message.count("一块")
                and not re.search(r"\d|#", r.text),
                "slots " + r.key + " " + r.text,
            )
    return {
        k: dict(n=len(rows), sha256=digest([vars(x) for x in rows])) for k, rows in blocks.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--csv", type=Path, default=ORIGINAL)
    a = p.parse_args()
    if a.prepare:
        for result, path in zip(prepare(a.raw, a.csv), (PARALLEL, SUPPORT), strict=True):
            if not path.exists():
                save(path, result)
            require(result == read(path), "external source changed")
    print(sha(TOPIC), {k: d["n"] for k, d in audit().items()})
