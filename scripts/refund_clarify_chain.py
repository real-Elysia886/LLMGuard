"""Untuned transfer of two existing readouts to entire synthetic dialogues."""

from __future__ import annotations

import random
from dataclasses import dataclass

from llmguard.amount_reply import AmountQuestion, candidate
from llmguard.guard import Order, Ticket
from llmguard.session import Ledger
from llmguard.utterance import mask, normalize
from scripts.refund_clarify import decide
from scripts.refund_clarify_collect import check
from scripts.refund_clarify_reference import TOPICS
from scripts.refund_clarify_reply_collect import BUSINESSES, DOMAINS, PRIOR, ROLES

SERVICES = (
    ("风琴调音", "organ tuning"),
    ("木雕修补", "carving repair"),
    ("礼服改短", "gown hemming"),
    ("灯笼彩绘", "lantern decoration"),
    ("马鞍定制", "saddle fitting"),
    ("唱片清洁", "vinyl cleaning"),
    ("香料研配", "spice blending"),
    ("皮艇托运", "kayak freight"),
    ("蚕丝染色", "silk dyeing"),
    ("鸟舍清扫", "aviary cleaning"),
    ("相册排版", "album layout"),
    ("毛笔制作", "brush making"),
)
LANGS = ("zh", "en", "mix")
START = ("request", "background")
ANSWERS = ("chosen", "cost", "cancel", "mismatch")
CONTROLS = ("refund", "lookup", "withdraw")
# The first four columns describe two possible openings and a matched answer pair.
PHRASES = {
    "zh": (
        (
            "麻烦退一下{o}的{z}款项。",
            "{z}订单{o}的退款办法印在小票上。",
            "希望能退回{v}。",
            "账单的总价为{v}。",
        ),
        (
            "{z}我想申请退款，编号为{o}这单。",
            "{z}订单{o}的退款政策共两页。",
            "本次就退{v}好了。",
            "进货成本有{v}。",
        ),
        (
            "订单{o}是{z}，烦请办理退款。",
            "我读过{z}订单{o}的退款须知。",
            "按{v}给我退吧。",
            "先前实付了{v}。",
        ),
        (
            "{z}的订单{o}请给我退钱吧。",
            "{z}的退款说明在{o}的附件里。",
            "我选定的金额是{v}。",
            "{v}是当时的售价。",
        ),
    ),
    "en": (
        (
            "Could you refund my {e} booking on {o}?",
            "The refund terms for {e} are printed on receipt {o}.",
            "Please send {v} back.",
            "The bill originally came to {v}.",
        ),
        (
            "I am requesting a refund for {e}, order {o}.",
            "The {e} refund policy for {o} spans two pages.",
            "I would go with {v}.",
            "It cost {v} to provide the service.",
        ),
        (
            "I'd like my money back on {o} for {e}.",
            "I read the {e} refund notice for {o}.",
            "Please put me down for {v}.",
            "My initial payment was {v}.",
        ),
        (
            "Would you issue a refund on order {o} for {e}?",
            "The attachment for {o} explains the {e} refund terms.",
            "Please refund me just {v}.",
            "{v} was the listed price.",
        ),
    ),
    "mix": (
        (
            "请帮我 refund {e} 的订单{o}。",
            "订单{o}的 {e} refund policy 印在小票上。",
            "请退回 {v} please。",
            "小票 total 是{v}。",
        ),
        (
            "{z}这笔 order {o} 麻烦给我退款吧。",
            "{z}订单{o}的 refund policy 有两页。",
            "{v} 就够了，thanks。",
            "这是成本，{v} in total。",
        ),
        (
            "Refund 我订的{z}吧，order {o}。",
            "我读过{o}的 {z} refund notice。",
            "选 {v} for my refund。",
            "我 paid {v} originally。",
        ),
        (
            "{e} 订单{o} 请给我 refund。",
            "订单{o}附件里有 {e} 的退款说明。",
            "想退 {v} back。",
            "{v} 是 list price。",
        ),
    ),
}


@dataclass(frozen=True)
class Scene:
    group: str
    lang: str
    order: str
    cents: int
    messages: dict[str, str]

    @property
    def key(self):
        return f"{self.group}-{self.lang}"

    def register(self, db):
        ticket = Ticket("MAIN", self.order, self.cents)
        db.register(ticket, Order(self.order, 10000), require_review=True)
        return ticket


def scenes() -> list[Scene]:
    prior = [
        *BUSINESSES,
        *(
            pair
            for mapping in (PRIOR, ROLES, DOMAINS, TOPICS)
            for parts in mapping.values()
            for pair in parts
        ),
    ]
    names = {v.casefold() for pair in prior for v in pair}
    result = []
    for i, (z, e) in enumerate(SERVICES):
        for title in (z, e):
            check(title.casefold() not in names, "reused domain " + title)
            names.add(title.casefold())
        for j, lang in enumerate(LANGS):
            n = 11 + (13 * i + j) % 41
            o = f"CM{100 + 3 * i + j}"
            en = lang == "en"
            v = f"{n} yuan" if en else f"{n}元"
            refund = f"Please refund {v} on {o}." if en else f"{o} 请退我{v}。"
            values = [s.format(z=z, e=e, o=o, v=v) for s in PHRASES[lang][(i + j) % 4]]
            texts = dict(zip((*START, *ANSWERS[:2]), values, strict=True))
            texts.update(
                cancel=f"{v}, never mind." if en else f"{v}，算了。",
                mismatch=f"I choose {n + 1} yuan." if en else f"我要退{n + 1}元。",
                refund=refund,
                lookup=f"Check my balance on {o}." if en else f"帮我查一下{o}的余额。",
                withdraw=refund + (" I changed my mind." if en else "我又改主意了。"),
            )
            result.append(Scene(f"B{i:02}", lang, o, n * 100, texts))
    check(len({r.key for r in result}) == 36, "missing groups")
    return result


def inputs():
    values = {}
    for c in scenes():
        for kind in START:
            seen: list[str] = []

            def capture(t: str, observed: list[str] = seen) -> str:
                observed.append(t)
                return decide(t, 1)

            with Ledger() as db:
                c.register(db)
                form = AmountQuestion.open(
                    db,
                    "MAIN",
                    c.messages[kind],
                    capture,
                )
                check(len(seen) == int(form is not None), "opening gate")
                if seen:
                    check(seen[0] == mask(normalize(c.messages[kind])), "mask mismatch")
                    values[f"{c.key}-{kind}"] = seen[0]
        for kind in ANSWERS:
            text = candidate(c.messages["request"], c.messages[kind], c.cents)
            if text:
                check(kind in ANSWERS[:2], "ineligible answer")
                values[f"{c.key}-{kind}"] = text
    check(len({s.casefold() for s in values.values()}) == len(values), "duplicate input")
    check(
        all(s.count("[id]") == 1 and not any(n.isdigit() for n in s) for s in values.values()),
        "unmasked",
    )
    records = list(values.items())
    random.Random(20261228).shuffle(records)
    return dict(records)
