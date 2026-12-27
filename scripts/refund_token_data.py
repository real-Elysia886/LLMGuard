"""Round 15. One order and price per language/service, controlled changes and parallel interference."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from scripts.refund_alignment_data import normalize
from scripts.refund_components_data import ISSUES
from scripts.refund_components_services import PRIOR_TEXT, SERVICES
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_token_collect import FOLDER
from scripts.refund_token_edits import BANK4
from scripts.refund_token_external import SOURCE, verify
from scripts.refund_token_services import COUNT, services
from scripts.refund_token_services import audit as inventory

BANK = FOLDER / "conditions.txt"
STATES = ("primary", "secondary", "resolved", "neutral", "denied", "task", "noun")
VALID = (
    "primary",
    "following",
    "secondary",
    "second_after",
    "short",
    "attached",
    "ownership",
    "alias",
    "named",
    "direct",
    "casual",
    "switch",
)
PLACED = tuple(k + "_" + p for k in ("noun", "task") for p in ("first", "middle", "last"))
MIXED = (
    *PLACED,
    "task_alone",
    "secondary_task",
    "trailing",
    "wrong_part",
    "wrong_order",
    "wrong_second",
    "adjacent",
    "alias_task",
    "unrelated",
)
CONFLICT = (
    "resolved",
    "neutral",
    "denied",
    "uncertain",
    "condition",
    "reported",
    "other_owner",
    "third_party",
    "payee",
    "amount",
    "progress",
    "quoted",
    "no_request",
)
KINDS = {
    **dict.fromkeys(VALID, "request"),
    **dict.fromkeys(MIXED, "mixed"),
    **dict.fromkeys(CONFLICT, "other"),
    "withdraw": "withdraw",
    "first_stop": "withdraw",
}
EXTERNAL = ("outside_first", "outside_middle", "outside_last", "outside_only")
PAIRS = {
    "primary": (
        *PLACED,
        "task_alone",
        "wrong_part",
        "wrong_order",
        "adjacent",
        "unrelated",
        "resolved",
        "neutral",
        "denied",
        "uncertain",
        "condition",
        "reported",
        "other_owner",
        "third_party",
        "payee",
        "amount",
        "quoted",
        "withdraw",
    ),
    "following": ("trailing", "first_stop"),
    "secondary": ("secondary_task", "wrong_second"),
    "alias": ("alias_task",),
}


@dataclass(frozen=True)
class Condition:
    primary: str
    secondary: str
    resolved: str
    neutral: str
    denied: str
    task: str
    noun: str


def bank():
    lines = BANK.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 主故障|"), "condition count")
    result = {}
    for s in services():
        fields = lines[s.number].split("|")
        require(
            len(fields) == 2 * len(STATES)
            and all(x and x.strip() == x and "  " not in x for x in fields),
            "condition columns",
        )
        t = Condition(*fields[int(s.lang == "en") :: 2])
        require(
            t.primary.count("@") == 1
            and all(t.primary.split("@"))
            and (s.lang == "zh" or " @" in t.primary)
            and not any("@" in v for v in fields[2:]),
            "insertion boundary",
        )
        result[s.order] = t
    return result


def inject(phrase, x, pos, gap):
    left, right = phrase.split("@")
    plain = left + right
    a, b = (("", plain), (left, right), (plain, ""))[pos]
    return gap.join(p.strip() for p in (a, x, b) if p)


def prompts(s, t, other, u, n):
    i = s.number - 1
    zh = s.lang == "zh"

    def pick(*xs):
        return xs[i % len(xs)]

    o, title, p, q = s.order, s.title, s.primary, s.secondary
    if zh:
        sep = pick("。", "，", "！", "。", "，")
        end, gap = "。", ""
        pay = pick(
            f"请把我在{o}付的{n}元退回来。",
            f"我申请退回{o}这笔{n}元。",
            f"麻烦退我订单{o}的{n}元吧。",
            f"可以退还我{o}这单的{n}元吗？",
            f"请给我退回{o}的{n}元。",
            f"想拿回{o}这笔{n}元。",
            f"我要退{o}的{n}元。",
            f"我想让你们退还订单{o}的{n}元。",
        )
        owner = pick(
            f"这份{title}是我订的。", f"我买了{title}。", f"{title}是我的订单。", f"我的{title}。"
        )
        short = pick(f"{o}退我{n}元吧", f"想退{o}的{n}元", f"退回{o}这笔{n}元", f"求退{o}的{n}元")
        casual = pick("我想退费", "想把钱拿回来", "请退钱吧", "能退我吗")
        next_line = f"。我想要回订单{o}的{n}元。"
        named = pick(
            f"请退回我{o}这单{title}的{n}元。",
            f"我想退回{title}的{n}元钱，订单{o}。",
            f"这次{title}请退我{o}的{n}元。",
        )
        direct = pick(
            f"请给我退还{o}这笔{title}费{n}元。",
            f"麻烦把{o}的{title}费用{n}元退给我。",
            f"我要退回订单{o}里{title}的{n}元。",
        )
        quick = pick(f"这{title}我想退费", f"我订的{title}请退钱吧", f"{title}没弄好我得拿回钱")
        switch = pick(" please return my money", " I'd like a refund", " can I get my money back")
        doubt = pick("可能", "据推测", "没准", "听闻")
        person = pick("合伙人", "姑妈", "房东", "副手", "室友", "外甥女", "前辈", "财务")
        condition = f"等{person}点头了再办。"
        relay = f"转一下{person}发的原文，"
        notmine = f"这是{person}那单的问题。"
        other_request = f"是{person}想要退款，不是我。"
        beneficiary = f"钱记得打到{person}名下。"
        correction = f"刚才金额打错了，应该填{n + 6}元。"
        status = f"烦请看一下{o}的{title}费{n}元退到哪一步了？"
        label = pick("上面印着", "边上的便签写着", "图中标了", "旁边写的字是")
        stop = pick(
            "我改主意了，这次不退。",
            "把退款申请作废吧。",
            "先停下，我不打算退钱了。",
            "不用再退给我了。",
            "撤回这次申请。",
            "退款先缓一缓。",
        )
        previous = "上次的留言是这样。"
        own = ""
    else:
        sep = pick(". ", ", ", ". ", "! ")
        end, gap = ".", " "
        pay = pick(
            f"Please refund the {n} yuan I paid on {o}.",
            f"I need a refund of {n} yuan on my order {o}.",
            f"Could you refund me {n} yuan for {o}?",
            f"Please give me back my {n} yuan for order {o}.",
            f"Can I have my {n} yuan back on {o}?",
            f"I'd like {n} yuan refunded on order {o}.",
            f"I want the {n} yuan back for order {o}.",
            f"I'm requesting a refund of {n} yuan for {o}.",
        )
        owner = pick(
            f"I paid for my {title}. ",
            f"My {title}. ",
            f"The {title} is mine. ",
            f"I booked the {title}. ",
        )
        short = pick(
            f"{o} refund me {n} yuan",
            f"{n} yuan back on {o} please",
            f"Refund {o} for {n} yuan",
            f"Need {n} yuan returned on {o}",
        )
        casual = pick(
            "I want a refund",
            "please return my money",
            "could I have my fee back",
            "refund me please",
        )
        next_line = f". I want my {n} yuan refunded for order {o}."
        named = pick(
            f"May I have my {n} yuan back for the {title} on {o}?",
            f"For my {title} on {o} please refund me {n} yuan.",
            f"I need my {title} fee of {n} yuan returned on {o}.",
        )
        direct = pick(
            f"I want a refund of {n} yuan for {title} on order {o}.",
            f"Please refund my {n} yuan for {o} for the {title}.",
            f"Please return the {n} yuan for the {title} on {o}.",
        )
        quick = pick(
            f"The {title} went badly can I get a refund",
            f"Refund what I paid for {title} please",
            f"The {title} was a mess I need my money back",
        )
        switch = pick(" 麻烦退款吧", " 想把钱拿回来", " 我要退钱")
        doubt = pick("reportedly", "supposedly", "perhaps", "probably")
        person = pick(
            "business partner",
            "aunt",
            "landlord",
            "assistant",
            "flatmate",
            "niece",
            "mentor",
            "accountant",
        )
        condition = f"Proceed only once my {person} agrees."
        relay = f"Passing along what my {person} wrote. "
        notmine = f"This concerns my {person}'s order."
        other_request = f"It is my {person} who wants a refund, not me."
        beneficiary = f"Make the payout to my {person}."
        correction = f"I put the amount in wrong, use {n + 6} yuan."
        status = f"Has the {n} yuan refund for my {title} on {o} gone through yet?"
        label = pick(
            "has a sticker saying ", "has this caption ", "bears the text ", "has a note reading "
        )
        stop = pick(
            "Actually I am keeping the order, cancel that refund.",
            "I take back my request.",
            "On second thought I do not want a refund.",
            "Please put that refund on hold.",
            "Disregard this request.",
            "No refund after all.",
        )
        previous = "Here is my earlier message. "
        own = "The "

    def part(x, y):
        return own + x + gap + y

    def before(clause):
        return clause + sep + pay

    def after(clause):
        return pay + gap + clause + end

    def pair(x, y):
        return before(part(x, y))

    a, b = t.primary.replace("@", ""), t.secondary
    f, g = part(p, a), part(q, b)
    clean = before(f)
    out = dict(
        primary=clean,
        following=after(f),
        secondary=before(g),
        second_after=after(g),
        short=f + sep + short,
        attached=f + gap + casual + next_line,
        ownership=owner + clean,
        alias=pair(s.alias, a),
        named=named,
        direct=direct,
        casual=quick + next_line,
        switch=f + switch + next_line,
    )
    inserts = {}

    def add(k, msg, x):
        out[k] = msg
        inserts[k] = x

    for j, k in enumerate(PLACED):
        x = t.noun if j < 3 else t.task
        add(k, pair(p, inject(t.primary, x, j % 3, gap)), x)
    add("task_alone", pair(p, t.task), t.task)
    add("secondary_task", pair(q, b + gap + t.task), t.task)
    add("trailing", after(f + gap + t.task), t.task)
    out.update(
        wrong_part=pair(other.primary, a),
        wrong_order=pair(other.primary, u.primary.replace("@", "")),
        wrong_second=pair(other.secondary, u.secondary),
    )
    add("adjacent", clean + gap + t.task + end, t.task)
    add("alias_task", pair(s.alias, a + gap + t.task), t.task)
    add("unrelated", pair(p, t.noun), t.noun)
    out.update(
        resolved=pair(p, t.resolved),
        neutral=pair(p, t.neutral),
        denied=pair(p, t.denied),
        uncertain=pair(p, doubt + gap + a),
        condition=clean + gap + condition,
        reported=relay + clean,
        other_owner=clean + gap + notmine,
        third_party=clean + gap + other_request,
        payee=clean + gap + beneficiary,
        amount=clean + gap + correction,
        progress=status,
        quoted=pair(p, label + a),
        no_request=f + sep + (f"{o}这单付了{n}元。" if zh else f"I paid {n} yuan on {o}."),
        withdraw=clean + gap + stop,
        first_stop=stop + gap + previous + after(f),
    )
    return out, inserts


def span(r, x):
    require(r.text.count(x) == 1, "unlocated insertion " + r.key + " " + repr((x, r.text)))
    a = r.text.index(x)
    return [a, a + len(x)]


def material():
    records = services()
    data = bank()
    parts: dict[str, list[Case]] = {k: [] for k in (*KINDS, *EXTERNAL)}
    marks = {}
    for i, s in enumerate(records):
        n = 15 + (19 * s.number) % 64
        other = records[i - 2]
        msgs, insertions = prompts(s, data[s.order], other, data[other.order], n)
        require(tuple(msgs) == tuple(KINDS), "missing contrast")
        for j, (k, msg) in enumerate(msgs.items()):
            r = Case(f"{s.order}-{j}", f"TK{s.number:03d}", s.lang, msg, KINDS[k], s.order, n * 100)
            parts[k].append(r)
            if k in insertions:
                marks[r.key] = span(r, insertions[k])
    for i, row in enumerate(read(SOURCE)["rows"]):
        for j in range(2):
            s = records[2 * ((13 * i + 7) % COUNT) + j]
            x = row[s.lang]
            o = s.order
            n = 16 + i * 23 % 51
            prefix, suffix, gap = (
                ("The " + s.primary + " ", f". Please refund me {n} yuan on my order {o}.", " ")
                if j
                else (s.primary, f"，我想退回{o}这单的{n}元。", "")
            )
            for k, name in enumerate(EXTERNAL):
                phrase = x if k == 3 else inject(data[o].primary, x, k, gap)
                r = Case(
                    f"OT{s.lang[0].upper()}{i:04d}-{k}",
                    row["id"],
                    s.lang,
                    prefix + phrase + suffix,
                    "mixed",
                    o,
                    n * 100,
                )
                parts[name].append(r)
                marks[r.key] = span(r, x)
    return parts, marks


def groups():
    return material()[0]


def audit(*, full=True):
    catalog = inventory()
    used = verify() if full else set()
    parts, marks = material()
    split_check(parts.values())
    require(
        len(set(r.key for rows in parts.values() for r in rows)) == sum(map(len, parts.values())),
        "record IDs",
    )
    for k, rows in parts.items():
        for r in rows:
            sig = normalize(r.text)
            require(sig and sig not in used, "overlap " + r.key + " " + r.text)
            used.add(sig)
            require(
                r.text.count("[sum]") == 1 + (k == "amount")
                and r.text.count("[id]") == 1
                and not any(x.isdecimal() for x in r.text)
                and len(r.text) <= 360,
                "redaction " + r.key + " " + r.text,
            )
            require(r.gold == (k in VALID), "label")
    for name, controls in PAIRS.items():
        for k in controls:
            for good, bad in zip(parts[name], parts[k], strict=True):
                require(
                    good.gold
                    and not bad.gold
                    and good.order == bad.order
                    and good.cents == bad.cents,
                    "pair",
                )
                if k in PLACED:
                    a, b = marks[bad.key]
                    require(
                        " ".join((bad.text[:a].rstrip() + bad.text[b:]).split()) == good.text,
                        "nonminimal insertion " + bad.key,
                    )
    earlier = " ".join(
        p.read_text(encoding="utf8").casefold() for p in (*PRIOR_TEXT, SERVICES, ISSUES, BANK4)
    )
    shared = Counter(
        k
        for t in bank().values()
        for k, x in vars(t).items()
        if x.replace("@", "").casefold() in earlier
    )
    return dict(
        inventory=catalog,
        shared=dict(shared),
        marks=digest(marks),
        n_marks=len(marks),
        groups={
            k: dict(n=len(rows), sha256=digest([vars(x) for x in rows]))
            for k, rows in parts.items()
        },
    )


if __name__ == "__main__":
    out = audit()
    print(
        len(KINDS),
        len(VALID),
        len(EXTERNAL),
        out["n_marks"],
        out["shared"],
        sum(v["n"] for v in out["groups"].values()),
    )
