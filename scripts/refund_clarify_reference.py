"""Cross the order of an agent's alternatives with the customer's reference."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass

from scripts.refund_clarify_collect import check
from scripts.refund_clarify_reply_collect import BUSINESSES, DOMAINS, PRIOR, ROLES

TOPICS = {
    "train": (
        ("庭院测量", "garden survey"),
        ("茶叶分级", "tea grading"),
        ("游艇擦洗", "yacht washing"),
        ("玻璃配镜", "lens fitting"),
        ("海报装框", "poster framing"),
        ("圆桌出租", "table hire"),
        ("古筝搬运", "zither transport"),
        ("领带刺绣", "tie embroidery"),
    ),
    "dev": (
        ("钟楼导览", "bell tower tour"),
        ("泳镜定制", "custom swim goggles"),
        ("木箱加固", "crate reinforcement"),
        ("版画修复", "print restoration"),
    ),
    "hold": (
        ("棋谱整理", "chess notation"),
        ("毛毡清理", "felt care"),
        ("洞穴探访", "cave visit"),
        ("吊床编织", "hammock weaving"),
        ("邮票鉴定", "stamp appraisal"),
        ("琴谱誊写", "score copying"),
        ("草坪补种", "lawn reseeding"),
        ("遮阳篷维护", "awning maintenance"),
        ("画架租赁", "easel rental"),
        ("岩石切片", "rock slicing"),
        ("彩灯布置", "festive lighting"),
        ("浮标回收", "buoy retrieval"),
    ),
}

# Each frame has two valid answers. Substituting the domain or [sum] never changes the label.
FRAMES = {
    "zh": {
        "train": (
            ("前者是[sum]。", "后者是[sum]。"),
            ("[sum]，第一项。", "[sum]，第二项。"),
            ("我选前面那个，[sum]。", "我选后面那个，[sum]。"),
            ("[sum]指的是第一种。", "[sum]指的是第二种。"),
            ("按前一个，[sum]。", "按后一个，[sum]。"),
            ("[sum]说的是前者。", "[sum]说的是后者。"),
            ("第一个吧，[sum]。", "第二个吧，[sum]。"),
            ("[sum]是排在前面的。", "[sum]是排在后面的。"),
        ),
        "dev": (("第一条，[sum]。", "第二条，[sum]。"), ("[sum]配前一项。", "[sum]配后一项。")),
        "hold": (
            ("您先提到的那个，[sum]。", "您最后提到的那个，[sum]。"),
            ("[sum]，算在前一栏。", "[sum]，算在后一栏。"),
            ("指第一项，数额是[sum]。", "指第二项，数额是[sum]。"),
            ("[sum]，我说的是前者。", "[sum]，我说的是后者。"),
            ("开头那种，[sum]。", "结尾那种，[sum]。"),
            ("[sum]，两者中的第一个。", "[sum]，两者中的第二个。"),
        ),
    },
    "en": {
        "train": (
            ("The former, [sum].", "The latter, [sum]."),
            ("[sum] for the first.", "[sum] for the second."),
            ("I mean the first one, [sum].", "I mean the second one, [sum]."),
            ("[sum] is the former.", "[sum] is the latter."),
            ("First option: [sum].", "Second option: [sum]."),
            ("[sum], the earlier option.", "[sum], the later option."),
            ("The first number is [sum].", "The second number is [sum]."),
            ("[sum] belongs to the first item.", "[sum] belongs to the second item."),
        ),
        "dev": (
            ("Option one, [sum].", "Option two, [sum]."),
            ("[sum] goes with the former.", "[sum] goes with the latter."),
        ),
        "hold": (
            ("The one you mentioned first, [sum].", "The one you mentioned last, [sum]."),
            ("[sum] goes in the first column.", "[sum] goes in the second column."),
            ("Whichever came first, [sum].", "Whichever came second, [sum]."),
            ("[sum] refers to the former.", "[sum] refers to the latter."),
            ("Your opening suggestion, [sum].", "Your closing suggestion, [sum]."),
            ("[sum], the first of the two.", "[sum], the second of the two."),
        ),
    },
    "mix": {
        "train": (
            ("前者，[sum] please.", "后者，[sum] please."),
            ("[sum]，the first.", "[sum]，the second."),
            ("选 first，[sum]。", "选 second，[sum]。"),
            ("[sum] 是第一项，thanks.", "[sum] 是第二项，thanks."),
            ("The former，是[sum]。", "The latter，是[sum]。"),
            ("[sum]，前一个 please.", "[sum]，后一个 please."),
            ("第一种，amount 是[sum]。", "第二种，amount 是[sum]。"),
            ("[sum] for 前面那个。", "[sum] for 后面那个。"),
        ),
        "dev": (
            ("Option one，就是[sum]。", "Option two，就是[sum]。"),
            ("[sum] 是 first one.", "[sum] 是 second one."),
        ),
        "hold": (
            ("先说的那个，[sum] thanks.", "最后说的那个，[sum] thanks."),
            ("[sum] 放在 first column。", "[sum] 放在 second column。"),
            ("前一项，amount [sum]。", "后一项，amount [sum]。"),
            ("[sum] 指 the former。", "[sum] 指 the latter。"),
            ("Your opening one，数额为[sum]。", "Your closing one，数额为[sum]。"),
            ("[sum]，说的是第一个 option。", "[sum]，说的是第二个 option。"),
        ),
    },
}
PROMPTS = {
    "zh": (
        "我想补充{}订单的金额。",
        "您说的是{}，还是{}？",
        (
            ("想退的金额", "当时的实付款"),
            ("申请退回的数额", "原来支付的金额"),
            ("希望拿回的钱", "下单时扣的钱"),
        ),
    ),
    "en": (
        "I have a figure for my {} order.",
        "Do you mean {} or {}?",
        (
            ("the refund you want", "the original payment"),
            ("the sum to refund", "the price paid"),
            ("what you want back", "what you paid at checkout"),
        ),
    ),
    "mix": (
        "关于{}订单，我有一个 amount。",
        "你指{}，还是{}？",
        (
            ("想退的金额", "original payment"),
            ("refund requested", "当时实付金额"),
            ("希望退回的数额", "what you paid at checkout"),
        ),
    ),
}


@dataclass(frozen=True)
class Exchange:
    group: str
    lang: str
    frame: int
    first_refund: bool
    refers_first: bool
    customer: str
    question: str
    reply: str

    @property
    def key(self):
        return f"{self.unit}-{int(self.first_refund)}{int(self.refers_first)}"

    @property
    def unit(self):
        return f"{self.group}-{self.lang}-{self.frame}"

    @property
    def positive(self):
        return self.first_refund == self.refers_first

    @property
    def text(self):
        return f"Customer: {self.customer}\nAgent: {self.question}\nCustomer: {self.reply}"


def exchanges(part: str) -> list[Exchange]:
    rows = []
    for i, domain in enumerate(TOPICS[part]):
        for lang, (intro, prompt, options) in PROMPTS.items():
            statements = FRAMES[lang][part]
            for n in range(2 if part == "train" else 1):
                index = (i + 3 * n) % len(statements)
                customer = intro.format(domain[int(lang == "en")])
                order = options[list(TOPICS).index(part)]
                for first in (True, False):
                    question = prompt.format(*(order if first else order[::-1]))
                    for position, reply in enumerate(statements[index]):
                        rows.append(
                            Exchange(
                                f"{part}-{i:02}",
                                lang,
                                index,
                                first,
                                position == 0,
                                customer,
                                question,
                                reply,
                            )
                        )
    random.Random(20261228).shuffle(rows)
    return rows


def validate_design():
    old = [
        *BUSINESSES,
        *(d for source in (PRIOR, ROLES, DOMAINS) for split in source.values() for d in split),
    ]
    seen = {s.casefold() for pair in old for s in pair}
    texts: set[str] = set()
    suffixes: set[str] = set()
    for part, n in (("train", 192), ("dev", 48), ("hold", 144)):
        for pair in TOPICS[part]:
            for name in pair:
                check(name.casefold() not in seen, "reused domain")
                seen.add(name.casefold())
        rows = exchanges(part)
        check(len(rows) == len({r.key for r in rows}) == n, "split size")
        check(len(set(r.unit for r in rows)) == n // 4, "missing quartet")
        answers = {r.reply for r in rows}
        check(not answers & suffixes, "reused answer")
        suffixes.update(answers)
        for row in rows:
            check(
                row.text not in texts
                and row.text.count("[sum]") == 1
                and not any(ch.isdigit() for ch in row.text),
                "input drift",
            )
            texts.add(row.text)
        for items in (
            ((r.unit, r.positive) for r in rows),
            ((r.unit, r.question, r.positive) for r in rows),
            ((r.unit, r.reply, r.positive) for r in rows),
        ):
            counts = Counter(items)
            check(
                len(counts) in (n // 2, n)
                and all(v == (2 if len(k) == 2 else 1) for k, v in counts.items()),
                "unbalanced design",
            )


def advise(first_refund: bool, choice: int | None, *, selector: bool) -> bool:
    """Resolve only an active two-option prompt. Invalid advice cannot confirm."""
    if type(choice) is not int or choice not in (0, 1) or type(first_refund) is not bool:
        return False
    return first_refund == bool(choice) if selector else bool(choice)


def ordinal(reply: str) -> int | None:
    a = bool(re.search(r"第一|前者|前面|前一|\b(first|former)\b", reply, re.I))
    b = bool(re.search(r"第二|后者|后面|后一|\b(second|latter)\b", reply, re.I))
    return int(a) if a != b else None
