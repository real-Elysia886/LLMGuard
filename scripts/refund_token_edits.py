"""Insert a marked distractor without changing the service, request or fault description."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.refund_components_context import BANK3
from scripts.refund_components_source import BANK, inventory
from scripts.refund_contrast_source import noises
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_span_source import samples
from scripts.refund_token_collect import FOLDER, SOURCES, Example, job, material, settings

BANK4 = FOLDER / "edits.txt"


def frames(zh, train, o, n):
    if zh and train:
        return (f"@。我想退回订单{o}的这笔{n}元。", f"我申请把{o}的{n}元退回给我。@。")
    if zh:
        return (f"@，请给我原路退回{o}的{n}元。", f"我想把{o}这单{n}元退回来。@。")
    if train:
        return (
            f"@. I want a refund for my order {o} of {n} yuan.",
            f"Please return my {n} yuan on {o}. @.",
        )
    return (
        f"@. Could I have a refund on order {o} for {n} yuan?",
        f"Please give me a refund of {n} yuan for {o}. @.",
    )


def insert(a, b, x, join):
    left = a.rstrip()
    right = b.lstrip()
    tail = join.join(s for s in (left, x, right) if s)
    pos = len(left) + (len(join) if left else 0)
    require(tail[pos : pos + len(x)] == x, "unmarked intrusion")
    return tail, ((pos, pos + len(x)),)


def scenarios(first, second, closed, other, neutral, noun, foreign, action, join):
    a, b = first.split("@")
    x, y = second.split("@")
    issue = a + b
    more = x + y
    yield "request", issue, ()
    yield "request", more, ()
    yield "resolved", closed, ()
    yield "resolved", other, ()
    yield "neutral", neutral, ()
    for pos, (left, right) in zip(
        ("before", "within", "after"), (("", issue), (a, b), (issue, "")), strict=True
    ):
        yield "noun_" + pos, *insert(left, right, noun, join)
    for pos, (left, right) in zip(
        ("before", "within", "after"), (("", more), (x, y), (more, "")), strict=True
    ):
        yield "foreign_" + pos, *insert(left, right, foreign, join)
    yield "foreign", foreign, ((0, len(foreign)),)
    yield "task", action, ((0, len(action)),)
    yield "task_after", *insert(issue, "", action, join)
    yield "task_before", *insert("", more, action, join)
    yield "reversal", join.join((issue, other)), ()


def edits():
    bank, context, edits = [p.read_text(encoding="utf8").splitlines() for p in (BANK, BANK3, BANK4)]
    require(len(edits) == len(bank) == len(context) == 37, "invalid edit bank")
    external = list(noises())
    assignments = samples()[2]["ids"]
    used = set()
    for split, i, lang, title, *_ in inventory():
        train = split == "train"
        idx = i if train else i + 24
        zh = lang == "zh"
        column = int(not zh)
        subject = bank[idx].split("|")[column]
        action = context[idx].split("|")[column::2][-1]
        values = edits[idx].split("|")[column::2]
        require(len(values) == 6 and all(v.strip() == v and v for v in values), "line " + str(idx))
        join = "" if zh else " "
        o = f"V{split[0].upper()}{lang[0].upper()}{i:03d}"
        n = 12 + idx * 5 % 29
        prefix = subject if zh else "The " + subject + " "
        for j, frame in enumerate(frames(zh, train, o, n)):
            src = external[(idx - 1) * 5 + 3 + j]
            tag = (src["id"], lang)
            require(src["id"] in assignments[split] and tag not in used, "source split")
            used.add(tag)
            first, second, closed, other, neutral, noun = values
            variants = scenarios(
                first, second, closed, other, neutral, noun, src[lang], action, join
            )
            for k, (kind, tail, marked) in enumerate(variants):
                r = Case(
                    f"{o}-{j}-{k}",
                    o + f"-{j}",
                    lang,
                    frame.replace("@", prefix + tail),
                    kind,
                    o,
                    n * 100,
                )
                require(
                    r.text.count("[id]") == r.text.count("[sum]") == 1
                    and not any(c.isdecimal() for c in r.text),
                    "slots " + r.key,
                )
                ex = Example(split, r, title, subject, tail, marked)
                start, end = ex.span
                require(
                    r.text[start:end] == tail and all(0 <= a < b <= len(tail) for a, b in marked),
                    "label drift",
                )
                yield ex


def checked():
    rows = list(edits())
    parts = [[ex.row for ex in rows if ex.split == s] for s in ("train", "dev")]
    split_check([*parts, *([x.row for x in material(k)[0]] for k in SOURCES)])
    require([len(x) for x in parts] == [1536, 768], "unexpected split")
    for key in ("train", "dev"):
        print(key, Counter(x.row.kind for x in rows if x.split == key), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--only-check", action="store_true")
    a = p.parse_args()
    cases = checked()
    if not a.only_check:
        job(a, "edits", cases, source=Path(__file__))
