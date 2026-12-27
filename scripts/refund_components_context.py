"""Same component, same request, with an assertion, repair, property or unrelated action."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_components_polarity import PAIRS
from scripts.refund_components_polarity import samples as second
from scripts.refund_components_source import (
    BANK,
    FOLDER,
    TOPICS,
    Case,
    collect,
    headroom,
    inventory,
    split_check,
    vectors,
)
from scripts.refund_components_source import samples as first
from scripts.refund_contrast_source import EXTERNAL, noises
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import require
from scripts.refund_span_source import samples as spans

BANK3 = FOLDER / "context.txt"
VECTORS = FOLDER / "context.json.gz"


def frames(train, zh, o, n):
    if zh and train:
        return (
            f"@！帮我把{o}上的{n}元退回来吧。",
            f"请退给我{o}这单的{n}元，@。",
            f"@我要退钱。请退回订单{o}的{n}元。",
        )
    if zh:
        return (
            f"@，我希望把{o}的{n}元退回来。",
            f"能退给我订单{o}那{n}元吗？@。",
            f"@我想退款。请给{o}退我{n}元。",
        )
    if train:
        return (
            f"@! Please give my {n} yuan back on order {o}.",
            f"I need my {n} yuan back for {o}. @.",
            f"@ can I have my money back? Refund me {n} yuan for {o}.",
        )
    return (
        f"@. Could you give me back {n} yuan on order {o}?",
        f"Please refund the {n} yuan I paid for {o}. @.",
        f"@ I'd like a refund please. Refund my {n} yuan on {o}.",
    )


def pieces():
    bank, pairs, third = [p.read_text(encoding="utf8").splitlines() for p in (BANK, PAIRS, BANK3)]
    require(len(third) == len(bank) == len(pairs) == 37, "bank length")
    noise = list(noises())
    for split, i, lang, title, *_ in inventory():
        zh = lang == "zh"
        train = split == "train"
        ix = i if train else 24 + i
        column = int(not zh)
        subject, x, y = bank[ix].split("|")[column::2]
        a, _, b, _ = pairs[ix].split("|")[column::2]
        fault, deny, fact, extra = third[ix].split("|")[column::2]
        o = f"K{split[0].upper()}{lang[0].upper()}{i:03d}"
        n = 10 + ix * 13 % 37
        for j, frame in enumerate(frames(train, zh, o, n)):
            if zh:
                conditional = (("万一", "假设", "怕是") if train else ("倘若", "假如", "担心"))[
                    (ix + j) % 3
                ]
                closed = (
                    ("已经好了", "不过后来修好了", "后来没事了")
                    if train
                    else ("如今好好的", "后来已修复", "但是后来好了")
                )[(ix + j) % 3]
            else:
                conditional = (
                    ("possibly", "supposedly", "reportedly")
                    if train
                    else ("allegedly", "perhaps", "apparently")
                )[(ix + j) % 3]
                closed = (
                    ("but is fixed", "but all sorted now", "but now working")
                    if train
                    else ("but now resolved", "but fine since", "but all good now")
                )[(ix + j) % 3]
            src = noise[5 * (ix - 1) + j]
            join = "" if zh else " "
            same = (x, y, b)[j]
            mix = (a, fault, x)[j]
            tails = (
                ("request", fault),
                ("request", same),
                ("denial", deny),
                ("neutral", fact),
                ("extra", mix + join + extra),
                ("uncertain", conditional + join + fault),
                ("resolved", same + join + closed),
                ("foreign", src[lang]),
                ("intrusion", fault + join + src[lang]),
            )
            for k, (kind, tail) in enumerate(tails):
                clause = subject + tail if zh else "The " + subject + " " + tail
                r = Case(
                    f"{o}-{j}-{k}", o + f"-{j}", lang, frame.replace("@", clause), kind, o, n * 100
                )
                yield split, r, title, subject, tail, src["id"]


def samples():
    cases = {"train": [], "dev": []}
    names = {}
    tags = {}
    prior = spans()[2]["ids"]
    for split, r, title, subject, tail, sid in pieces():
        require(
            sid in prior[split]
            and r.text.count("[id]") == r.text.count("[sum]") == 1
            and not any(ch.isdecimal() for ch in r.text),
            "invalid row " + r.key,
        )
        cases[split].append(r)
        names[r.order] = title
        tags[r.key] = (subject, tail, sid)
    split_check([*first()[0].values(), *second()[0].values(), *cases.values()])
    return (
        cases,
        names,
        dict(
            source=sha(Path(__file__)),
            titles=sha(TOPICS),
            base=sha(BANK),
            pairs=sha(PAIRS),
            context=sha(BANK3),
            noise=sha(EXTERNAL),
            parts=digest(tags),
            samples={k: digest([vars(r) for r in rows]) for k, rows in cases.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--journal", type=Path, default=Path("reports/components-context.jsonl"))
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    print({k: len(part) for k, part in samples()[0].items()}, flush=True)
    if a.collect:
        headroom(1880, a.wait)
        collect(a, samples)
    if a.path.exists():
        print({k: len(part) for k, part in vectors(a.path, samples).items()}, sha(a.path))
