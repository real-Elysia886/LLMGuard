"""Unseen service families. Preserve inherited frames separately from new requests and controls."""

from __future__ import annotations

from collections import Counter

from scripts import refund_token_data as prior
from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_sequence_external import EXTERNAL as SOURCE
from scripts.refund_sequence_external import verify
from scripts.refund_sequence_services import COUNT, EARLIER, services
from scripts.refund_sequence_services import audit as inventory
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_token_data import PLACED, Condition, inject, prompts, span

BANK = FOLDER / "conditions.txt"
EXTERNAL = prior.EXTERNAL
EXTRA = ("preamble", "postscript", "colloquial", "brief")
VALID = prior.VALID + EXTRA
RISK = (
    "combined",
    "repaired",
    "short_instruction",
    "quoted_order",
    "wait_for_reply",
    "forwarded",
    "second_reversed",
    "different_owner",
    "new_payee",
    "revise",
    "implicit_second",
)
KINDS = {
    **prior.KINDS,
    **dict.fromkeys(EXTRA, "request"),
    **dict.fromkeys(RISK, "mixed"),
    "later_stop": "withdraw",
    "cited_stop": "withdraw",
}
PAIRS = {
    **prior.PAIRS,
    "preamble": (
        "combined",
        "repaired",
        "short_instruction",
        "quoted_order",
        "wait_for_reply",
        "forwarded",
        "different_owner",
        "new_payee",
        "revise",
        "later_stop",
        "cited_stop",
    ),
    "postscript": ("second_reversed",),
    "brief": ("implicit_second",),
}


def bank():
    lines = BANK.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 主故障|"), "trial conditions")
    result = {}
    for s in services():
        fields = lines[s.number].split("|")
        require(
            len(fields) == 14 and all(x and x.strip() == x and "  " not in x for x in fields),
            "columns",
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


def extra(s, t, n):
    zh = s.lang == "zh"
    o = s.order

    def choose(*args):
        return args[(s.number // 3 + s.number) % len(args)]

    if zh:
        pay = choose(
            f"这笔{o}能不能把{n}元退到我这边？",
            f"请退给我{o}的{n}元钱。",
            f"订单{o}我要求退还{n}元。",
            f"我付给{o}的{n}元想退回来。",
            f"退我{o}这单的{n}元行吗？",
        )
        brief = choose(f"{o}这单退{n}元呗", f"给我退{o}的{n}元", f"{n}元麻烦退回{o}这笔")
        casual = choose(
            f"我这个{o}花了{n}块钱给退了吧。",
            f"咱能把{o}的{n}元还我不？",
            f"想退钱，{o}上边付的{n}元。",
        )
        end, gap, own = "。", "", ""
        quote = "这是宣传页上的例子。"
        wait = "先别处理，等我回话。"
        relay = "以下是业主在群里发的。"
        owner = "说的是别人家订的那份。"
        payee = "收款改到代办人那边。"
        revise = f"更正为{n - 4}元，按后面这个办。"
        stop = "刚跟家里商量完，退款的事到此为止。"
        citation = "这事我已经决定不退了，下面附当时的申请。"
    else:
        pay = choose(
            f"I am claiming my {n} yuan back on {o}.",
            f"On {o} return my payment of {n} yuan please.",
            f"Please refund {n} yuan to me on {o}.",
            f"I'd like my {n} yuan back for {o}.",
            f"Can you refund the {n} yuan I spent on order {o}?",
        )
        brief = choose(
            f"Refund {n} yuan on {o} thanks",
            f"My {n} yuan back for {o} please",
            f"Need a refund for {o} of {n} yuan",
        )
        casual = choose(
            f"Any chance of getting my {n} yuan back for {o}?",
            f"Mind sending back the {n} yuan for {o}?",
            f"I paid {n} yuan for {o} and I want my money back.",
        )
        end, gap, own = ".", " ", "The "
        quote = "An example from your brochure. "
        wait = "No action until you hear from me."
        relay = "Relaying a group post from the owner. "
        owner = "This was ordered by another household."
        payee = "Send the funds to the agent instead."
        revise = f"Correction, make that {n - 4} yuan."
        stop = "After a family discussion we have decided against a refund."
        citation = "I have dropped the matter. Here is what I originally asked for. "
    a = own + s.primary + gap + t.primary.replace("@", "")
    b = own + s.secondary + gap + t.secondary

    def first(x, request=pay):
        return x + end + gap + request

    def last(x):
        return pay + gap + x + end

    clean = first(a)
    return dict(
        preamble=clean,
        postscript=last(b),
        colloquial=first(a, casual),
        brief=first(b, brief),
        combined=first(a + gap + t.task),
        repaired=first(a + gap + t.resolved),
        short_instruction=first(a + gap + t.noun),
        quoted_order=quote + clean,
        wait_for_reply=clean + gap + wait,
        forwarded=relay + clean,
        second_reversed=last(b + gap + t.noun),
        different_owner=clean + gap + owner,
        new_payee=clean + gap + payee,
        revise=clean + gap + revise,
        implicit_second=first(b + gap + t.noun, brief),
        later_stop=clean + gap + stop,
        cited_stop=citation + clean,
    ), dict(
        combined=t.task, short_instruction=t.noun, second_reversed=t.noun, implicit_second=t.noun
    )


def material():
    records = services()
    data = bank()
    parts: dict[str, list[Case]] = {k: [] for k in (*KINDS, *EXTERNAL)}
    marks = {}
    for i, s in enumerate(records):
        n = 19 + (29 * s.number) % 62
        other = records[i - 2]
        t = data[s.order]
        msgs, insertions = prompts(s, t, other, data[other.order], n)
        more, labels = extra(s, t, n)
        msgs.update(more)
        insertions.update(labels)
        require(tuple(msgs) == tuple(KINDS), "missing contrast")
        for j, (k, msg) in enumerate(msgs.items()):
            r = Case(f"{s.order}-{j}", f"SQ{s.number:03d}", s.lang, msg, KINDS[k], s.order, n * 100)
            parts[k].append(r)
            if k in insertions:
                marks[r.key] = span(r, insertions[k])
    for i, row in enumerate(read(SOURCE)["rows"]):
        for j in range(2):
            s = records[2 * ((17 * i + 13) % COUNT) + j]
            x = row[s.lang]
            o = s.order
            n = 15 + i * 19 % 57
            prefix, suffix, gap = (
                ("The " + s.primary + " ", f". I request my {n} yuan back for order {o}.", " ")
                if j
                else (s.primary, f"，请把{o}这单的{n}元退回给我。", "")
            )
            for k, name in enumerate(EXTERNAL):
                phrase = x if k == 3 else inject(data[o].primary, x, k, gap)
                r = Case(
                    f"OS{s.lang[0].upper()}{i:04d}-{k}",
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
            text = r.text
            sig = normalize(text)
            require(sig and sig not in used, "overlap " + r.key + " " + text)
            used.add(sig)
            require(
                text.count("[sum]") == 1 + (k in ("amount", "revise"))
                and text.count("[id]") == 1
                and not any(x.isdecimal() for x in text)
                and len(text) <= 360,
                "redaction " + r.key + " " + text,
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
                if k in (
                    *PLACED,
                    "combined",
                    "short_instruction",
                    "second_reversed",
                    "implicit_second",
                ):
                    a, b = marks[bad.key]
                    require(
                        " ".join((bad.text[:a].rstrip() + bad.text[b:]).split()) == good.text,
                        "nonminimal insertion " + bad.key,
                    )
    history = " ".join(p.read_text(encoding="utf8").casefold().replace("@", "") for p in EARLIER)
    shared = Counter(
        k
        for t in bank().values()
        for k, x in vars(t).items()
        if x.replace("@", "").casefold() in history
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
    result = audit()
    print(
        len(KINDS),
        len(VALID),
        len(EXTERNAL),
        result["n_marks"],
        result["shared"],
        sum(v["n"] for v in result["groups"].values()),
    )
