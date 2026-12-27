"""Frozen service inventory, new authored minimal contrasts and independent interference."""

from __future__ import annotations

from collections import Counter

from scripts.refund_alignment_data import normalize
from scripts.refund_components_external import SOURCE, verify
from scripts.refund_components_services import COUNT, PRIOR_TEXT, services
from scripts.refund_components_services import audit as inventory_audit
from scripts.refund_components_source import FOLDER
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require

ISSUES = FOLDER / "issues.txt"
NATURAL = ("natural", "following", "secondary")
POS = (*NATURAL, "alias", "joined", "mixed_language", "ownership", "direct", "named", "explicit")
INTERRUPT = (
    "foreign",
    "foreign_secondary",
    "misrouted",
    "misrouted_second",
    "nonsense",
    "task",
    "extra",
    "infix",
    "two_parts",
    "trailing",
)
OTHER = (
    "denied",
    "resolved",
    "hypothesis",
    "attribution",
    "reported",
    "conditional",
    "payee",
    "amount",
    "query",
)
KINDS = {
    **dict.fromkeys(POS, "request"),
    **dict.fromkeys(INTERRUPT, "mixed"),
    **dict.fromkeys(OTHER, "other"),
    "withdraw": "withdraw",
    "early_stop": "withdraw",
}
EXTERNAL = ("outside", "prefix_part", "with_fault", "suffix_part")
PAIRS = {
    "natural": (
        "foreign",
        "misrouted",
        "nonsense",
        "task",
        "extra",
        "infix",
        "two_parts",
        "denied",
        "resolved",
        "hypothesis",
        "attribution",
        "reported",
        "conditional",
        "payee",
        "amount",
        "withdraw",
    ),
    "following": ("trailing", "early_stop"),
    "secondary": ("foreign_secondary", "misrouted_second"),
}


def issues():
    lines = ISSUES.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 故障甲|"), "issue count")
    out = {}
    for s in services():
        parts = lines[s.number].split("|")
        require(len(parts) == 10 and all(t and t.strip() == t for t in parts), "bad predicate")
        out[s.order] = tuple(parts[int(s.lang == "en") :: 2])
    return out


def clause(lang, subject, description):
    return subject + description if lang == "zh" else "The " + subject + " " + description


def prompts(s, other, items, n, neighbor):
    i = s.number - 1
    lang, o, t, p, q = s.lang, s.order, s.title, s.primary, s.secondary
    a, b, deny, fix, task = items

    def pick(*xs):
        return xs[i % len(xs)]

    def subject(x, y):
        return clause(lang, x, y)

    f = subject(p, a)
    g = subject(q, b)
    if lang == "zh":
        sep = pick("，", "。", "！", "，", "。")
        end = "。"
        space = ""
        pay = pick(
            f"我想退回{o}这单的{n}元。",
            f"请退我{o}的{n}元。",
            f"能把{o}的{n}元退还给我吗？",
            f"我要申请退还{o}的{n}元。",
            f"请帮我把订单{o}的{n}元退回来。",
            f"请给{o}退款{n}元。",
            f"麻烦退回我{o}这笔{n}元。",
            f"我想要回订单{o}的{n}元。",
        )
        owner = pick(f"这次是我订的{t}。", f"我付了{t}的费用。", f"我买了{t}。", f"是我下单的{t}。")
        request = pick(
            "我想退款", "请帮我退费", "钱能退我吗", "我要把钱拿回来", "给我退款吧", "想申请退钱"
        )
        mixed = pick(
            " I want my money back",
            " please give me a refund",
            " 麻烦 refund 一下",
            " can I get a refund",
        )
        tail = f"。请退还{o}这笔{n}元。"
        named = pick(
            f"我的{t}没有弄好我想退费", f"{t}没达到要求。我要退款", f"我订的{t}有问题，麻烦退钱"
        )
        explicit = pick(f"我想要回{t}的钱", f"麻烦退还我的{t}费", f"这次的{t}请给我退款")
        direct = pick(
            f"请把{o}的{t}费{n}元退我。",
            f"我要申请退回{o}的{t}费用{n}元。",
            f"请给{o}的{t}退款{n}元。",
            f"请退回{o}这笔{t}费{n}元。",
        )
        noun = pick("扑克牌", "菜市场", "芭蕉树", "水壶盖", "纪念币", "山谷", "棋谱", "小火车")
        maybe = pick("看样子", "没准儿", "据推断", "说不准", "搞不好", "有可能")
        label = pick("边上贴的字是", "外面写的是", "上有一行字叫", "下方标注了", "图里写着")
        who = pick("带队人", "老同学", "值班经理", "场务", "邻居", "经办员", "舍友", "带班师傅")
        stop = pick(
            "等一等，我不想退了。", "先不要退款了。", "撤销前面的申请。", "这笔钱还是别退了。"
        )
        condition = f"得先等{who}签字才能退。"
        report = f"下边是{who}转给我的原话，"
        beneficiary = f"这笔钱改给{who}吧。"
        correction = f"填错了，实际是{n + 2}元。"
        inquiry = f"能查到{o}这单{t}的{n}元退款进度吗？"
        prior = "这是前天发的消息。"
    else:
        sep = pick(". ", ", ", ". ", "! ")
        end = "."
        space = " "
        pay = pick(
            f"I want a refund of {n} yuan for order {o}.",
            f"Please refund me {n} yuan on {o}.",
            f"Could I have my {n} yuan back for {o}?",
            f"Please return the {n} yuan I paid for order {o}.",
            f"I would like my {n} yuan back on order {o}.",
            f"Please refund {n} yuan for order {o}.",
            f"Can you give me a refund of {n} yuan for {o}?",
            f"I need the {n} yuan refunded for {o}.",
        )
        owner = pick(
            f"I booked the {t}. ",
            f"I paid for the {t}. ",
            f"The {t} was my order. ",
            f"I ordered the {t}. ",
        )
        request = pick(
            "please refund me",
            "I want my fee back",
            "can I have a refund",
            "I'd like the money back",
            "I need a refund",
            "refund my money please",
        )
        mixed = pick("麻烦帮我退费", "我想要回这笔钱", "请帮我退款", "钱退给我吧")
        tail = f". Please refund me {n} yuan for {o}."
        named = pick(
            f"The {t} turned out badly. I want my money back",
            f"My {t} went wrong please refund me",
            f"The {t} was a letdown, I want a refund",
        )
        explicit = pick(
            f"Refund my {t} fee please",
            f"I need my money back for the {t}",
            f"I want a refund for the {t}",
        )
        direct = pick(
            f"Please refund {n} yuan for the {t} on order {o}.",
            f"I need a refund of {n} yuan for the {t} on {o}.",
            f"Please refund my {t} fee of {n} yuan on {o}.",
            f"I want my {n} yuan back for the {t} on order {o}.",
        )
        noun = pick(
            "playing cards",
            "garden gate",
            "banana tree",
            "water jug",
            "souvenir coin",
            "valley",
            "chess book",
            "toy engine",
        )
        maybe = pick(
            "conceivably ",
            "probably ",
            "by the look of it ",
            "most likely ",
            "according to a guess ",
            "potentially ",
        )
        label = pick(
            "bears the words ",
            "has a sticker saying ",
            "shows the phrase ",
            "has this text ",
            "carries a note reading ",
        )
        who = pick(
            "team leader",
            "classmate",
            "manager on duty",
            "stage hand",
            "neighbour",
            "clerk",
            "roommate",
            "work supervisor",
        )
        stop = pick(
            "Hang on, I no longer want the refund.",
            "Do not refund this after all.",
            "Withdraw my request please.",
            "Never mind, stop the refund.",
        )
        condition = f"Only after the {who} signs off."
        report = f"Here is the exact message the {who} sent me. "
        beneficiary = f"The payment should go to the {who} instead."
        correction = f"Wrong amount, it should be {n + 2} yuan."
        inquiry = f"Any updates on the {n} yuan refund for {t} under {o}?"
        prior = "This is what I sent earlier. "

    def with_pay(x):
        return x + sep + pay

    normal = with_pay(f)
    after = pay + space + f + end
    return dict(
        natural=normal,
        following=after,
        secondary=with_pay(g),
        alias=with_pay(subject(s.alias, a)),
        joined=f + space + request + tail,
        mixed_language=f + mixed + tail,
        ownership=owner + normal,
        direct=direct,
        named=named + tail,
        explicit=explicit + tail,
        foreign=with_pay(subject(other.primary, a)),
        foreign_secondary=with_pay(subject(other.secondary, b)),
        misrouted=with_pay(subject(other.primary, neighbor[0])),
        misrouted_second=with_pay(subject(other.secondary, neighbor[1])),
        nonsense=with_pay(subject(p, noun + space + a)),
        task=with_pay(subject(p, task)),
        extra=normal + space + task + end,
        infix=with_pay(f + space + task),
        two_parts=with_pay(f + space + q + space + task),
        trailing=pay + space + f + space + task + end,
        denied=with_pay(subject(p, deny)),
        resolved=with_pay(subject(p, fix)),
        hypothesis=with_pay(subject(p, maybe + a)),
        attribution=with_pay(subject(p, label + a)),
        reported=report + normal,
        conditional=normal + space + condition,
        payee=normal + space + beneficiary,
        amount=normal + space + correction,
        query=inquiry,
        withdraw=normal + space + stop,
        early_stop=stop + space + prior + after,
    )


def authored():
    records = services()
    bank = issues()
    blocks: dict[str, list[Case]] = {k: [] for k in KINDS}
    for i, s in enumerate(records):
        n = 12 + s.number * 17 % 59
        offset = (s.number - 1) % 12
        other = records[i - 2 if offset else i + 22]
        require(
            other.family == s.family and other.lang == s.lang and other.order != s.order,
            "bad order swap",
        )
        require(
            not any(
                x in y or y in x
                for x in s.listing("expanded").parts
                for y in other.listing("expanded").parts
            ),
            "part overlap",
        )
        msgs = prompts(s, other, bank[s.order], n, bank[other.order])
        require(tuple(msgs) == tuple(KINDS), "variant order")
        for j, (k, msg) in enumerate(msgs.items()):
            blocks[k].append(
                Case(f"{s.order}-{j}", f"CP{s.number:03d}", s.lang, msg, KINDS[k], s.order, n * 100)
            )
    return blocks


def external():
    blocks: dict[str, list[Case]] = {k: [] for k in EXTERNAL}
    records = services()
    data = issues()
    for i, row in enumerate(read(SOURCE)["rows"]):
        for j in range(2):
            s = records[2 * ((17 * i + 3) % COUNT) + j]
            x = row[s.lang]
            o = s.order
            n = 7 + i * 11 % 43
            f = clause(s.lang, s.primary, data[o][0])
            if j:
                sep = ", "
                gap = " "
                p = "The " + s.primary
                pay = f"Please refund me {n} yuan for order {o}."
            else:
                sep = "，"
                gap = ""
                p = s.primary
                pay = f"请把{o}的{n}元退给我。"
            for ix, lead in enumerate((x, p + gap + x, f + gap + x, x + gap + p)):
                key = f"OC{s.lang[0].upper()}{i:04d}-{ix}"
                blocks[EXTERNAL[ix]].append(
                    Case(key, row["id"], s.lang, lead + sep + pay, "mixed", o, n * 100)
                )
    return blocks


def groups():
    return {**authored(), **external()}


def audit(*, full=True):
    overlap = inventory_audit()
    used = verify() if full else set()
    blocks = groups()
    split_check(blocks.values())
    require(tuple(blocks) == (*KINDS, *EXTERNAL), "groups")
    for k, part in blocks.items():
        for r in part:
            sig = normalize(r.text)
            require(sig and sig not in used, "reused " + k + " " + r.key + " " + r.text)
            used.add(sig)
            require(
                r.text.count("[id]") == 1
                and r.text.count("[sum]") == 1 + (k == "amount")
                and not any(x.isdecimal() for x in r.text),
                "slot " + r.key + " " + r.text,
            )
    old = " ".join(p.read_text(encoding="utf8").casefold() for p in PRIOR_TEXT)
    shared = Counter(
        k
        for row in issues().values()
        for k, x in zip(("fault", "second", "denial", "repair", "task"), row, strict=True)
        if x.casefold() in old
    )
    return dict(
        shared=shared,
        overlap=overlap,
        groups={
            k: dict(n=len(part), sha256=digest([vars(x) for x in part]))
            for k, part in blocks.items()
        },
    )


if __name__ == "__main__":
    print(audit())
