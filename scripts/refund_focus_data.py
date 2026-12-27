"""Independent bilingual service families and counterfactuals for the locked focus agent."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.refund_components_book import Book, Listing
from scripts.refund_eval import read
from scripts.refund_focus_external import TARGET
from scripts.refund_grounding_rules import Catalog
from scripts.refund_intent_data import digest
from scripts.refund_sequence_data import BANK as LAST
from scripts.refund_sequence_services import EARLIER, TITLES
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require
from scripts.refund_token_data import inject

BANK = FOLDER / "focus-services.txt"
FAMILIES = ("accessibility", "sports", "exhibits", "kitchen", "events")
POSITIVE = ("standard", "reverse", "secondary", "short", "novel", "direct")
INSERTS = ("first", "middle", "last")
NEGATIVE = (
    *INSERTS,
    "action",
    "attribute",
    "restored",
    "other_part",
    "forward",
    "wait",
    "owner",
    "payee",
    "amount",
    "withdraw",
    "quote",
    "suppress",
    "condition",
    "status",
    "trailing",
    "negated",
    "reverse_task",
)
EXTERNAL = ("outside_first", "outside_middle", "outside_last", "outside_only")
GROUPS = (*POSITIVE, *NEGATIVE, *EXTERNAL)


@dataclass(frozen=True)
class Service:
    number: int
    lang: str
    title: str
    part: str
    fault: str
    second: str
    other: str
    attribute: str
    instruction: str

    @property
    def order(self):
        return f"FC{self.lang[0].upper()}{self.number:03d}"

    @property
    def family(self):
        return FAMILIES[(self.number - 1) // 8]

    @property
    def amount(self):
        return 18 + (self.number * 13) % 71

    def listing(self):
        return Listing(self.order, self.title, 1, (self.part, self.second))


def services():
    lines = BANK.read_text(encoding="utf8").splitlines()
    require(len(lines) == 41 and lines[0].startswith("# 业务|"), "focus service count")
    earlier = " ".join(
        p.read_text(encoding="utf8").casefold().replace("@", "") for p in (*EARLIER, TITLES, LAST)
    )
    rows = []
    for i, line in enumerate(lines[1:], 1):
        cols = line.split("|")
        require(len(cols) == 14 and all(x.strip() == x and x for x in cols), "catalogue")
        for j, lang in enumerate(("zh", "en")):
            s = Service(i, lang, *cols[j::2])
            s.listing()
            require(
                s.fault.count("@") == 1
                and all(s.fault.split("@"))
                and all(
                    x.replace("@", "").casefold() not in earlier
                    for x in (s.title, s.fault, s.other, s.attribute)
                ),
                "inherited text " + s.title,
            )
            rows.append(s)
    require(len({s.title for s in rows}) == len({s.part for s in rows}) == 80, "reused service")
    return rows


def catalog():
    return Catalog(tuple((s.order, s.title) for s in services()))


def book():
    return Book(s.listing() for s in services())


def compose(s, other, extra=None):
    zh = s.lang == "zh"
    i = s.number - 1
    o, n = s.order, s.amount
    p = s.part
    a = s.fault.replace("@", "")
    if zh:
        gap, end, own = "", "。", ""
        pay = (
            f"请把我在{o}付的{n}元退回来。",
            f"我想让你们退还订单{o}的{n}元。",
            f"麻烦退我订单{o}的{n}元吧。",
            f"我申请退回{o}这笔{n}元。",
        )[i % 4]
        quick = (f"想退{o}的{n}元", f"{o}这单退{n}元呗", f"求退{o}的{n}元")[i % 3]
        novel = (
            f"这单{o}花的{n}元劳驾原路返还给我。",
            f"能把{o}的{n}块钱退给我么？",
            f"{o}这单的{n}元我想拿回来。",
            f"能否帮我把在{o}付的{n}元退还给我？",
        )[i % 4]
        direct = f"请退回我{o}这单{s.title}的{n}元。"
        restore = "不过师傅已经修好了"
        forward = "以下照抄邻居的留言。"
        wait = "等我明天回电再办。"
        owner = "用的其实是室友那单。"
        payee = "请把钱转给领队。"
        amount = f"我刚才写错了，改成{n + 2}元。"
        stop = "刚改主意了，不用再退了。"
        quote = "我已经决定不退了，附上旧记录。"
        suppress = "先别动这笔钱。"
        cond = "只有负责人点头才执行。"
        status = f"能查下{o}这笔{s.title}的{n}元退款到哪儿了吗？"
        neg = "完全没有问题"
    else:
        gap, end, own = " ", ". ", "The "
        pay = (
            f"Please give me back my {n} yuan for order {o}.",
            f"I am claiming my {n} yuan back on {o}.",
            f"I want the {n} yuan back for order {o}.",
            f"Please refund the {n} yuan I paid on {o}.",
        )[i % 4]
        quick = (
            f"My {n} yuan back for {o} please",
            f"Refund {o} for {n} yuan",
            f"Refund {n} yuan on {o} thanks",
        )[i % 3]
        novel = (
            f"Would you kindly return the {n} yuan I spent on {o}?",
            f"Could I get back the {n} yuan that went on order {o}?",
            f"I'd appreciate a refund of my {n} yuan on {o}.",
            f"I'm looking to get my {n} yuan back for {o}.",
        )[i % 4]
        direct = f"I want a refund of {n} yuan for {s.title} on order {o}."
        restore = "but the technician has already fixed it"
        forward = "Copying a note from the next stall. "
        wait = "Wait for my call tomorrow before acting."
        owner = "It was actually my roommate's order."
        payee = "Pay the group leader instead."
        amount = f"I got the amount wrong, make that {n + 2} yuan."
        stop = "I changed my mind, no refund after all."
        quote = "I decided against a refund. Here is my old note. "
        suppress = "Leave the money alone for now."
        cond = "Only proceed if the manager agrees."
        status = f"Has my {n} yuan refund for {s.title} on {o} gone through yet?"
        neg = "has no problems at all"

    def before(tail, request=pay, part=p):
        return own + part + gap + tail + end + request

    def after(tail):
        return pay + gap + own + p + gap + tail + end.strip()

    if extra is not None:
        return {
            k: before(inject(s.fault, extra, j, gap) if j < 3 else extra)
            for j, k in enumerate(EXTERNAL)
        }
    standard = before(a)
    return dict(
        standard=standard,
        reverse=after(a),
        secondary=before(s.other, part=s.second),
        short=before(s.other, quick, s.second),
        novel=before(a, novel),
        direct=direct,
        **{k: before(inject(s.fault, s.instruction, j, gap)) for j, k in enumerate(INSERTS)},
        action=before(s.instruction),
        attribute=before(s.attribute),
        restored=before(a + gap + restore),
        other_part=before(a, part=other.part),
        forward=forward + standard,
        wait=standard + gap + wait,
        owner=standard + gap + owner,
        payee=standard + gap + payee,
        amount=standard + gap + amount,
        withdraw=standard + gap + stop,
        quote=quote + standard,
        suppress=standard + gap + suppress,
        condition=standard + gap + cond,
        status=status,
        trailing=standard + gap + s.instruction + end.strip(),
        negated=before(neg),
        reverse_task=after(a + gap + s.instruction),
    )


def group(r):
    return GROUPS[int(r.key.split("-")[1])]


def cases():
    bank = services()
    result = []

    def add(s, tag, source, examples):
        for k, msg in examples.items():
            r = Case(
                f"{tag}-{GROUPS.index(k)}",
                source,
                s.lang,
                msg,
                "request"
                if k in POSITIVE
                else "withdraw"
                if k in ("withdraw", "quote", "suppress")
                else "mixed",
                s.order,
                s.amount * 100,
            )
            require(
                r.text.count("[id]") == 1
                and r.text.count("[sum]") == 1 + (k == "amount")
                and len(r.text) <= 360
                and not any(x.isdecimal() for x in r.text),
                "redaction " + r.key + " " + r.text,
            )
            result.append(r)

    for i, s in enumerate(bank):
        rows = compose(s, bank[i - 2])
        require(tuple(rows) == POSITIVE + NEGATIVE, "missing controls")
        for k in INSERTS:
            require(
                " ".join(rows[k].replace(s.instruction, "").split()).replace(" .", ".")
                == rows["standard"],
                "insertion drift " + s.order,
            )
        add(s, s.order, f"FC{s.number:03d}", rows)
    external = read(TARGET)
    require(
        digest(external) == "e99e5ce21f818630d01474b923f722b94d90cc2c67deab7115f9ffcf1f3a4b58",
        "external inventory",
    )
    for i, x in enumerate(external["rows"]):
        for j in (0, 1):
            s = bank[2 * ((i * 17 + 3) % 40) + j]
            add(s, f"XF{s.lang[0].upper()}{i:03d}", x["id"], compose(s, None, x[s.lang]))
    require(
        len({r.text for r in result}) == len({r.key for r in result}) == len(result) == 3040,
        "duplicate or missing examples",
    )
    return result


if __name__ == "__main__":
    from collections import Counter

    records = cases()
    print(Counter((r.lang, r.gold) for r in records), digest([vars(r) for r in records]))
