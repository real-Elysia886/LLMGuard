"""Matched predicates for contextual sequence supervision. No prior trial inputs or outputs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.refund_components_source import BANK, inventory
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_token_collect import SOURCES, Example, job, material, settings
from scripts.refund_token_edits import edits, insert

FOLDER = DATA / "sequence"
PAIRS = FOLDER / "pairs.txt"
SOURCE = FOLDER / "paired.json.gz"


def examples(a, b, action, attribute, resolved, gap):
    yield "request", a.replace("@", ""), ()
    yield "request", b.replace("@", ""), ()
    yield "neutral", attribute, ()
    yield "resolved", resolved, ()
    for pair in (a, b):
        x, y = pair.split("@")
        issue = x + y
        yield "before", *insert("", issue, action, gap)
        yield "inside", *insert(x, y, action, gap)
        yield "after", *insert(issue, "", action, gap)
    yield "operation", action, ((0, len(action)),)
    yield "recovered", gap.join((a.replace("@", ""), resolved)), ()


def frames(zh, train, o, n):
    if zh:
        if train:
            return f"@，麻烦把我在{o}付的{n}元退回。", f"请退回我这单{o}的{n}元。@。"
        return f"@。退给我订单{o}这笔{n}元吧。", f"这次{o}请退我{n}元。@。"
    if train:
        return (
            f"@. Please give me my {n} yuan back for {o}.",
            f"I'd like a {n} yuan refund for order {o}. @.",
        )
    return (
        f"@. I'd like you to refund {n} yuan on {o}.",
        f"I request a refund for {o} of {n} yuan. @.",
    )


def source():
    lines = PAIRS.read_text(encoding="utf8").splitlines()
    names = BANK.read_text(encoding="utf8").splitlines()
    require(
        len(lines) == len(names) == 37 and lines[0].startswith("# 故障甲|"),
        "need 36 paired subjects",
    )
    for split, i, lang, title, *_ in inventory():
        train = split == "train"
        zh = lang == "zh"
        pos = i if train else 24 + i
        fields = lines[pos].split("|")
        require(
            len(fields) == 10 and all(t.strip() == t and t for t in fields), "fields " + str(pos)
        )
        tags = fields[int(not zh) :: 2]
        require(
            all(x.count("@") == 1 and all(x.split("@")) for x in tags[:2])
            and not any("@" in x for x in tags[2:]),
            "missing insertion site",
        )
        subject = names[pos].split("|")[int(not zh)]
        o = f"Y{split[0].upper()}{lang[0].upper()}{i:03}"
        n = 14 + pos * 11 % 43
        prefix = subject if zh else "The " + subject + " "
        first, second, action, attribute, resolved = tags
        for j, f in enumerate(frames(zh, train, o, n)):
            for k, (kind, tail, mark) in enumerate(
                examples(first, second, action, attribute, resolved, "" if zh else " ")
            ):
                r = Case(
                    f"{o}-{j}-{k}",
                    f"{o}-{j}",
                    lang,
                    f.replace("@", prefix + tail),
                    kind,
                    o,
                    n * 100,
                )
                ex = Example(split, r, title, subject, tail, mark)
                require(
                    r.text.count("[id]") == r.text.count("[sum]") == 1
                    and not any(c.isdecimal() for c in r.text)
                    and r.text[slice(*ex.span)] == tail,
                    "unbound " + r.key,
                )
                for a, b in mark:
                    require(tail[a:b] == tags[2], "incorrect action span")
                yield ex


def checked():
    rows = list(source())
    parts = [[x.row for x in rows if x.split == s] for s in ("train", "dev")]
    require([len(p) for p in parts] == [1152, 576], "unexpected set")
    split_check(
        [*parts, [x.row for x in edits()], *([x.row for x in material(k)[0]] for k in SOURCES)]
    )
    for field in ("title", "subject", "tail"):
        tr, dev = ({getattr(x, field) for x in rows if x.split == s} for s in ("train", "dev"))
        require(not tr & dev, "training overlap " + field + " " + str(tr & dev))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.set_defaults(folder=FOLDER)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    rows = checked()
    print(Counter((x.split, x.row.lang, x.row.kind) for x in rows), flush=True)
    if not args.audit:
        job(args, "paired", rows, source=Path(__file__))
