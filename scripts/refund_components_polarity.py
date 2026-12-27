"""Additional supervision on failed functions vs explicit denial and recovery."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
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
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import require

PAIRS = FOLDER / "polarity.txt"
VECTORS = FOLDER / "polarity.json.gz"


def pieces():
    base = BANK.read_text(encoding="utf8").splitlines()
    pairs = PAIRS.read_text(encoding="utf8").splitlines()
    require(len(pairs) == len(base) == 37, "bank length")
    for split, i, lang, title, *_ in inventory():
        zh = lang == "zh"
        train = split == "train"
        ix = i if train else 24 + i
        subject = base[ix].split("|")[int(not zh)]
        tails = pairs[ix].split("|")[int(not zh) :: 2]
        require(len(tails) == 4 and len(set(tails)) == 4, "invalid minimal set")
        o = f"D{split[0].upper()}{lang[0].upper()}{i:03d}"
        n = 9 + i * 7 % 31
        if zh and train:
            frames = (
                f"@，我要申请退回{o}的{n}元。",
                f"请给{o}退我{n}元吧。@。",
                f"@我要退款。麻烦退{o}的{n}元。",
                f"{o}这单是我买的，@，请退回{n}元。",
            )
        elif zh:
            frames = (
                f"@，请退回{o}这单的{n}元给我。",
                f"可以把{o}的{n}元退我吗？@。",
                f"@钱请退还给我。请给{o}退款{n}元。",
                f"订单{o}是我付的，@。我要退回{n}元。",
            )
        elif train:
            frames = (
                f"@. Refund my {n} yuan on order {o} please.",
                f"Please give me my {n} yuan back for {o}. @.",
                f"@ I want a refund. Give me back {n} yuan for {o}.",
                f"Order {o} is mine. @. Refund me {n} yuan.",
            )
        else:
            frames = (
                f"@. I'd like my {n} yuan back for order {o}.",
                f"Can you refund me {n} yuan for order {o} please? @.",
                f"@ I want my payment back. Refund {n} yuan on order {o}.",
                f"I placed order {o}. @. Please give me my {n} yuan back.",
            )
        for j, frame in enumerate(frames):
            for k, tail in enumerate(tails):
                clause = subject + tail if zh else "The " + subject + " " + tail
                kind = ("request", "denial", "request", "intact")[k]
                r = Case(
                    f"{o}-{j}-{k}", o + f"-{j}", lang, frame.replace("@", clause), kind, o, n * 100
                )
                yield split, r, title, subject, tail


def samples():
    cases = {"train": [], "dev": []}
    names = {}
    tags = {}
    for split, r, title, subject, tail in pieces():
        require(
            r.text.count("[id]") == r.text.count("[sum]") == 1
            and not any(ch.isdecimal() for ch in r.text),
            "invalid row " + r.key,
        )
        cases[split].append(r)
        names[r.order] = title
        tags[r.key] = (subject, tail)
    split_check([*first()[0].values(), *cases.values()])
    return (
        cases,
        names,
        dict(
            source=sha(Path(__file__)),
            titles=sha(TOPICS),
            base=sha(BANK),
            pairs=sha(PAIRS),
            parts=digest(tags),
            samples={k: digest([vars(r) for r in rows]) for k, rows in cases.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--journal", type=Path, default=Path("reports/components-polarity.jsonl"))
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    print({k: len(part) for k, part in samples()[0].items()}, flush=True)
    if a.collect:
        headroom(1880, a.wait)
        collect(a, samples)
    if a.path.exists():
        print({k: len(part) for k, part in vectors(a.path, samples).items()}, sha(a.path))
