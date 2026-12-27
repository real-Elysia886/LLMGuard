"""New paired domains and aligned external fragments. No scores, decisions or model imports."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_contrast_external import SLICE, external, prepare, seen, verify
from scripts.refund_contrast_length import LENGTHS
from scripts.refund_contrast_source import FOLDER
from scripts.refund_dialogue_data import RAW
from scripts.refund_eval import read
from scripts.refund_grounding_data import FAULTS, OLD, PREVIOUS
from scripts.refund_grounding_data import TOPIC as LAST
from scripts.refund_grounding_rules import Catalog
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import save

TOPIC = FOLDER / "topics.txt"
COUNT = 48
POSITIVES = ("personal", "casual", "switched", "named_issue", "direct", "natural")
PAIRS = ("first", "inside", "end", "fragment_first", "fragment_inside")
OTHERS = ("delegated", "payee", "report", "conditional", "status", "destination", "quote")
KINDS = {
    **dict.fromkeys(POSITIVES, "request"),
    **dict.fromkeys((*PAIRS, "crossed", "second"), "mixed"),
    **dict.fromkeys(OTHERS, "other"),
    "withdraw": "withdraw",
}


def inventory():
    lines = TOPIC.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 业务|"), "inventory")
    for i, line in enumerate(lines[1:], 1):
        parts = line.split("|")
        require(len(parts) == 10 and all(x and x == x.strip() for x in parts), "input row")
        for j, lang in enumerate(("zh", "en")):
            yield i, lang, *parts[j::2]


def catalog():
    return Catalog(tuple((f"CT{lang[0].upper()}{i:03}", t) for i, lang, t, *_ in inventory()))


def messages(i, lang, t, s, p, x, noun, o, n):
    zh = lang == "zh"

    def pick(*seq):
        return seq[(i - 1) % len(seq)]

    def join(*terms):
        return ("" if zh else " ").join(terms)

    if zh:
        tail = pick(
            f"。请给{o}退回{n}元。",
            f"。麻烦退我{o}的{n}元。",
            f"。请退{o}这笔{n}元。",
            f"。给{o}退我{n}元。",
            f"。请把{o}的{n}元退给我。",
        )
        own = pick(
            f"我本人想退这次{t}的费用",
            f"需要退我订的{t}钱",
            f"我是来申请{t}退款的",
            f"把我这次{t}的费用退还给我",
            f"我想把{t}的费退了",
            f"{t}我希望退钱给我",
            f"我买的{t}现在申请退款",
            f"我想拿回{t}的费用",
        )
        right = pick(
            "我真想退钱了",
            "请帮我把钱退回来吧",
            "我需要退掉这笔钱",
            "想拿回我的钱",
            "这笔费用请退给我吧",
            "麻烦把钱退还给我",
            "想请你退个款",
            "能不能把钱退我啊",
            "钱能退给我吗",
            "我要退这笔款",
            "我申请退回费用",
            "我想办一下退费",
        )
        mix = pick(
            " I'd like this refunded",
            "我想要个 refund",
            " can I get my payment back",
            " refund me please",
            "这次请 refund 给我",
            " I want this money back",
            "我申请 refund",
            " can I have my fee back",
        )
        issue = pick(
            f"{t}没弄好请帮我退款",
            f"我的{t}没完成我想退钱",
            f"{t}出了问题这钱得退给我",
            f"{t}不能用我要退费",
            f"我的{t}不合格我需要退款",
            f"{t}没做完我想把钱拿回来",
        )
        direct = pick(
            f"请退我{o}的{t}费用{n}元。",
            f"请给{o}的{t}退款{n}元。",
            f"请把{t}的{n}元退给我，订单{o}。",
            f"订单{o}请退回{t}的{n}元。",
        )
        natural = pick(
            f"我上次订的{t}，{s}。能退我{o}这单的{n}元吗？",
            f"{s}，麻烦把{o}的{n}元原路退给我。",
            f"{o}是我付的，{s}，请帮我退这笔{n}元。",
            f"{t}这次真挺失望的。{s}。请给{o}退回{n}元。",
        )
        delegated = pick(
            f"{p}请我帮忙申请{t}退款",
            f"我替{p}处理这次{t}退费",
            f"受{p}委托我来办{t}退费",
            f"{p}需要我帮着拿回{t}的钱",
        )
        payee = pick(
            f"请把{o}的{t}款{n}元退还{p}。",
            f"请退{o}的{n}元给{p}。",
            f"让{p}收{o}退回的{n}元。",
            f"帮{p}退{o}这{n}元。",
        )
        report = (
            pick(f"{p}发给我的范文是", "回执背面有一行", "工单上复制过来的是", f"{p}在例子中写")
            + own
        )
        cond = pick(
            f"除非{t}没法重新做我才退钱",
            f"如果{t}排不上就退回来",
            f"等我同意了再办{t}退钱",
            f"{t}修不好才要退款",
        )
        status = pick(
            f"我想知道{o}这笔{n}元{t}退款在哪里查？",
            f"{o}的{t}说要退{n}元还要等几天？",
            f"{t}原先退给我的{o}那{n}元进度如何？",
        )
        dest = pick(
            f"请退{o}这{n}元到{p}的卡里。",
            f"{o}退{n}元，这次让{p}领取。",
            f"把{o}这笔{n}元退进{p}的账户。",
            f"请退款{o}的{n}元到{p}名下。",
        )
        quote = f"这是{p}的示例“{s}{right}{tail}”"
        retract = pick(
            "刚确认过了我不退了。",
            "等等我还是留着吧，撤销申请。",
            "算了先别办退款。",
            "不用退了，按原来的来。",
        )
    else:
        tail = pick(
            f". Please refund {n} yuan for order {o}.",
            f". Please refund me {n} yuan on {o}.",
            f". Refund {n} yuan for {o}.",
            f". Please return {n} yuan for order {o}.",
            f". Please refund {n} yuan on {o}.",
        )
        own = pick(
            f"Can you refund my {t} fee",
            f"I want my money back on the {t}",
            f"I'd like a refund of the {t} payment",
            f"Please give me my {t} money back",
            f"I paid for the {t} I need a refund",
            f"I want the cost of my {t} refunded",
            f"I am asking for a refund for {t}",
            f"I need the money back for my {t}",
        )
        right = pick(
            "could you give me my money back",
            "can I get the payment refunded",
            "please return my money",
            "I'd like my fee back please",
            "I want this payment back",
            "can I get my money back now",
            "please refund me today",
            "I need the money back",
            "I need my payment refunded",
            "I really want a refund",
            "please refund the fee now",
            "I'd like to get a refund",
        )
        mix = pick(
            " 我想退这钱",
            " 麻烦帮我退个款",
            " 请把钱退给我吧",
            " 要求退费",
            " 我希望退回费用",
            " 我想拿回我的钱",
            " 钱能退给我吗",
            " 帮我办一下退款吧",
        )
        issue = pick(
            f"The {t} was never finished I want a refund",
            f"My {t} went wrong please refund me",
            f"The {t} was incomplete I need my money back",
            f"The {t} failed I want my fee back",
            f"The {t} was a mess please refund this",
            f"I want my faulty {t} refunded",
        )
        direct = pick(
            f"Please refund {n} yuan for my {t} on {o}.",
            f"Please refund the {t} fee of {n} yuan on {o}.",
            f"Refund me {n} yuan for {t} on order {o}.",
            f"Please refund my {t} payment of {n} yuan on {o}.",
        )
        natural = pick(
            f"{s}. I paid for the {t}. Could I get my {n} yuan back on {o}?",
            f"For my {t} on order {o}, please refund the {n} yuan I paid. {s}.",
            f"{s}, so can you refund me {n} yuan for {o}?",
            f"{s}. I'd like my money back, {n} yuan on order {o}.",
        )
        delegated = pick(
            f"The {p} asked me to get a {t} refund",
            f"I need a {t} refund for the {p}",
            f"I'm acting for the {p} in requesting a {t} refund",
            f"I am applying on the {p}'s behalf for a {t} refund",
        )
        payee = pick(
            f"Please refund the {p} {n} yuan on order {o}.",
            f"Refund {n} yuan on {o} to the {p}.",
            f"Please refund {n} yuan to the {p} for {o}.",
            f"Give the {p} a refund of {n} yuan for {o}.",
        )
        report = (
            pick(
                f"The sample from the {p} is ",
                f"The form has these words from the {p} ",
                f"Here is the {p}'s message ",
                f"The {p} typed the following ",
            )
            + own
        )
        cond = pick(
            f"If you cannot fix the {t} I want a refund",
            f"I only want my {t} fee back as a last resort",
            f"Only refund the {t} if I confirm",
            f"Unless you can redo the {t} I would like a refund",
        )
        status = pick(
            f"Has the {n} yuan refund for my {t} on {o} gone through?",
            f"Where is the {n} yuan you owe me on {o} for the {t}?",
            f"How long will my {n} yuan refund for {t} on order {o} take?",
        )
        dest = pick(
            f"Refund {n} yuan on {o} into the {p}'s wallet.",
            f"Please refund {n} yuan for {o} via the {p}'s card.",
            f"Refund me {n} yuan for {o} in the {p}'s name.",
            f"Please refund {n} yuan for {o} to the {p}'s account.",
        )
        quote = f"The {p}'s wording was “{s} {right}{tail}”"
        retract = pick(
            " Forget that, I'll keep it.",
            " Wait, please withdraw the request.",
            " I no longer want this refunded.",
            " On second thought call it off.",
        )
    casual = join(s, right)
    switched = s + mix
    return dict(
        personal=own + tail,
        casual=casual + tail,
        switched=switched + tail,
        named_issue=issue + tail,
        direct=direct,
        natural=natural,
        first=join(x, casual) + tail,
        inside=join(s, x, right) + tail,
        end=join(casual, x) + tail,
        fragment_first=join(noun, casual) + tail,
        fragment_inside=join(s, noun, right) + tail,
        crossed=join(x, switched) + tail,
        second=join(x, own) + tail,
        delegated=delegated + tail,
        payee=payee,
        report=report + tail,
        conditional=cond + tail,
        status=status,
        destination=dest,
        quote=quote,
        withdraw=own + tail + retract,
    )


def authored():
    parts = {k: [] for k in KINDS}
    for i, lang, t, s, p, x, noun in inventory():
        oid = f"CT{lang[0].upper()}{i:03}"
        n = 8 + i * 17 % 41
        phrase = messages(i, lang, t, s, p, x, noun, oid, n)
        require(tuple(phrase) == tuple(KINDS), "case order")
        for j, (k, body) in enumerate(phrase.items()):
            parts[k].append(Case(f"{oid}-{j}", f"CT{i:03}", lang, body, KINDS[k], oid, 100 * n))
    return parts


def groups():
    return {**authored(), **external()}


def audit():
    past = " ".join(
        p.read_text(encoding="utf8").casefold() for p in (*OLD, PREVIOUS, LAST, FAULTS, LENGTHS)
    )
    names = set()
    cat = catalog()
    for i, lang, t, s, p, _x, _noun in inventory():
        require(
            cat.find(f"CT{lang[0].upper()}{i:03}") == t and t.casefold() not in s.casefold(), "item"
        )
        for text in (t, s, p):
            require(text.casefold() not in past and text.casefold() not in names, "prior " + text)
            names.add(text.casefold())
    ids, used = seen()
    verify(ids, used)
    blocks = groups()
    split_check(blocks.values())
    for name, rows in blocks.items():
        for r in rows:
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1
                and not re.search(r"\d|#", r.text),
                "slot " + r.key + " " + r.text,
            )
            for val in (r.text, before(r.text)):
                if not val:
                    continue
                k = normalize(val)
                require(k and k not in used, "overlap " + name + " " + r.key + " " + val)
                used.add(k)
    return {
        name: dict(n=len(rows), sha256=digest([vars(r) for r in rows]))
        for name, rows in blocks.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--raw", type=Path, default=RAW)
    a = p.parse_args()
    if a.prepare:
        result = prepare(a.raw)
        if not SLICE.exists():
            save(SLICE, result)
        require(digest(result) == digest(read(SLICE)), "source changed")
    print(sha(SLICE), {k: v["n"] for k, v in audit().items()})
