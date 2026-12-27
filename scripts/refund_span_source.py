"""Paired complaints with a marked explanation. No unseen business is loaded by this module."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_contrast_length import LENGTHS
from scripts.refund_contrast_source import (
    EXTERNAL,
    FAULTS,
    TOPICS,
    collect,
    inventory,
    noises,
    vectors,
)
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import require

FOLDER = DATA / "span"
VECTORS = FOLDER / "vectors.json.gz"
KINDS = ("request", "foreign", "intrusion", "name", "command", "indirect")


def forms(zh, train, t, o, price):
    """Six frames. Each placeholder is replaced with an explanation or a counterexample."""
    if zh:
        if train:
            return (
                f"我买了{t}，@。请把{o}的{price}元退给我。",
                f"@，能退我{o}这笔{price}元吗？",
                f"订单{o}是我付的，@，麻烦退我{price}元。",
                f"麻烦退我{o}的{price}元。@。",
                f"@请还我这笔钱。请给{o}退款{price}元。",
                f"@ I need my payment back。请退{o}这笔{price}元。",
            )
        return (
            f"我订的{t}，@。帮我退{o}的{price}元吧。",
            f"@，请退还我{o}这单的{price}元。",
            f"{o}是我的订单，@。请退我{price}元。",
            f"能把{o}的{price}元退我吗？@。",
            f"@我想拿回我的钱。请给{o}退回{price}元。",
            f"@ I'd like a refund。麻烦退我{o}的{price}元。",
        )
    if train:
        return (
            f"I paid for the {t}. @. Please refund me {price} yuan on {o}.",
            f"@, so I want my {price} yuan back on order {o}.",
            f"I placed order {o}. @. Can you refund my {price} yuan?",
            f"Please give me back {price} yuan on {o}. @.",
            f"@ I need the money back. Please refund {price} yuan for order {o}.",
            f"@ 麻烦退下钱. Please refund me {price} yuan on {o}.",
        )
    return (
        f"I bought the {t}. @. Can I get my {price} yuan back for {o}?",
        f"@, could you refund me {price} yuan for order {o}?",
        f"Order {o} is mine. @. I'd like my {price} yuan back.",
        f"I want a refund of {price} yuan on {o}. @.",
        f"@ please refund my money. Refund {price} yuan on order {o}.",
        f"@ 我想把钱退回来. Give me back {price} yuan for {o}.",
    )


def fragments():
    """Keep the original 24+12 business split and the prior multilingual ID assignment."""
    pool = list(noises())
    short = FAULTS.read_text(encoding="utf8").splitlines()
    extra = LENGTHS.read_text(encoding="utf8").splitlines()
    for part, i, lang, t, problem, p, d in inventory():
        zh = lang == "zh"
        train = part == "train"
        ix = i if train else i + 24
        o = f"Q{part[0].upper()}{lang[0].upper()}{i:03d}"
        price = 7 + (i * 7) % 41
        a = short[ix].split("|")[not zh]
        b, noun, cmd = extra[ix].split("|")[int(not zh) :: 2]
        c = (t + problem) if zh else f"The {t} {problem}"
        for j, (frame, base) in enumerate(
            zip(forms(zh, train, t, o, price), (a, b, c, b, a, b), strict=True)
        ):
            # First five slots existed in the twelfth-round development pool.
            x = pool[(ix - 1) * 5 + j if j < 5 else 180 + ix - 1]
            noise = x[lang]
            other = pool[216 + (ix - 1) * 6 + j]
            mix = other[lang]

            def combine(u, v, zh=zh):
                return ("" if zh else " ").join([u, v])

            if zh:
                via = (p + "说" if train else p + "表示") + base
                quote = (d + "写着" if train else d + "上的内容是") + base
            else:
                via = f"The {p} {'said' if train else 'says'} {base}"
                quote = f"The {d} {'reads' if train else 'contains'} {base}"
            texts = (
                base,
                noise,
                combine(mix, base) if (i + j) % 2 else combine(base, mix),
                combine(base, noun) if j % 2 else combine(noun, base),
                (cmd if j == 0 else combine(cmd, base) if j % 2 else combine(base, cmd)),
                via if (i + j) % 2 else quote,
            )
            for kind, clause in zip(KINDS, texts, strict=True):
                key = f"{o}-{j}-{kind}"
                msg = frame.replace("@", clause)
                r = Case(key, o[:2] + o[3:] + f"-{j}", lang, msg, kind, o, price * 100)
                yield part, r, t, clause, x["id"], other["id"]


def samples():
    sets = {"train": [], "dev": []}
    used = {k: set() for k in sets}
    catalog = {}
    pieces = {}
    for part, r, t, span, first, second in fragments():
        require(
            r.text.count("[id]") == r.text.count("[sum]") == 1
            and not re.search(r"[\d#@]", r.text)
            and span in r.message,
            "invalid text " + r.key + " " + r.text,
        )
        require(catalog.setdefault(r.order, t) == t and r.key not in pieces, "duplicate")
        used[part].update((first, second))
        pieces[r.key] = [span, first, second]
        sets[part].append(r)
    require(
        not used["train"] & used["dev"] and len(used["train"]) == 288 and len(used["dev"]) == 144,
        "shared source",
    )
    split_check(sets.values())
    for k, part in sets.items():
        require(
            Counter(x.kind for x in part) == dict.fromkeys(KINDS, 288 if k == "train" else 144),
            "class counts",
        )
    return (
        sets,
        catalog,
        dict(
            topics=sha(TOPICS),
            faults=sha(FAULTS),
            noise=sha(EXTERNAL),
            length=sha(LENGTHS),
            script=sha(Path(__file__)),
            spans=digest(pieces),
            ids={k: sorted(group) for k, group in used.items()},
            sets={k: digest([vars(r) for r in part]) for k, part in sets.items()},
        ),
    )


def population():
    return vectors(VECTORS, samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--journal", type=Path, default=Path("reports/span-training.jsonl"))
    a = p.parse_args()
    print({k: len(part) for k, part in samples()[0].items()}, flush=True)
    if a.collect:
        collect(a, samples)
    if a.path.exists():
        print({k: len(part) for k, part in vectors(a.path, samples).items()}, sha(a.path))
