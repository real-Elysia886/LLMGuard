"""Longer fault descriptions and shorter intrusions, using only the earlier business splits."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_contrast_source import FOLDER, collect, inventory, samples, vectors
from scripts.refund_grounding_source import FAULTS
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import Case, split_check
from scripts.refund_shift_eval import require

LENGTHS = FOLDER / "lengths.txt"
MORE = FOLDER / "lengths.json.gz"
KINDS = ("request", "noun_first", "noun_inside", "extra_first", "extra_inside")


def examples():
    prior, items, meta = samples()
    used = {normalize(before(r.text)) for part in prior.values() for r in part}
    lines = LENGTHS.read_text(encoding="utf8").splitlines()
    require(len(lines) == 37, "inventory")
    sets = {"train": [], "dev": []}
    for split, i, lang, *_ in inventory():
        train = split == "train"
        zh = lang == "zh"
        index = i + (0 if train else 24)
        fault, noun, extra = lines[index].split("|")[int(not zh) :: 2]
        short = FAULTS.read_text(encoding="utf8").splitlines()[index].split("|")[not zh]
        oid = f"V{split[0].upper()}{lang[0].upper()}{i:03d}"
        price = 5 + i * 11 % 43
        r = next(x for x in prior[split] if x.order == oid)
        tail = r.message[r.message.index("。" if zh else ".") :]

        def pick(*args, i=i):
            return args[(i - 1) % len(args)]

        if zh:
            phrases = (
                (
                    fault,
                    pick("请给我退回费用", "我想要回这笔钱", "我要办退款", "能退还给我吗")
                    if train
                    else pick("我需要办退款", "请把这钱退我", "我来退钱了"),
                ),
                (
                    fault,
                    pick(
                        "please refund me now",
                        "I need a refund please",
                        "I want this refunded",
                        "could you refund me",
                    )
                    if train
                    else pick(
                        "can I have a refund", "please give me a refund", "I need my fee back"
                    ),
                ),
                (
                    short,
                    pick("我想要退钱", "我要拿回我的钱", "我就想退个款", "请给我退款吧")
                    if train
                    else pick("请给我退钱", "我想办退费", "我想退款了"),
                ),
            )
        else:
            phrases = (
                (
                    fault,
                    pick(
                        "I want my money back",
                        "I'd like this refunded",
                        "I need a refund now",
                        "could you refund me",
                    )
                    if train
                    else pick(
                        "please give me a refund", "I need my money back", "I want the fee back"
                    ),
                ),
                (
                    fault,
                    pick("我想退款", "麻烦退一下钱", "给我退钱吧", "请把钱还我")
                    if train
                    else pick("帮我把费用退回来", "我需要退费", "我想拿回这笔钱"),
                ),
                (
                    short,
                    pick(
                        "I would like my money back",
                        "I really need a refund",
                        "please refund the money",
                        "I need this money back",
                    )
                    if train
                    else pick(
                        "I want my fee refunded",
                        "please give me a refund",
                        "refund my money please",
                    ),
                ),
            )

        def join(*parts, zh=zh):
            return (
                re.sub(r"(?<=[一-鿿]) (?=[一-鿿])", "", " ".join(parts)) if zh else " ".join(parts)
            )

        for j, (left, right) in enumerate(phrases):
            group = oid + "-L" + str(j)
            for kind, lead in zip(
                KINDS,
                (
                    join(left, right),
                    join(noun, left, right),
                    join(left, noun, right),
                    join(extra, left, right),
                    join(left, extra, right),
                ),
                strict=True,
            ):
                row = Case(group + "-" + kind, group, lang, lead + tail, kind, oid, 100 * price)
                sig = normalize(before(row.text))
                require(
                    sig
                    and sig not in used
                    and row.text.count("[sum]") == row.text.count("[id]") == 1
                    and not re.search(r"\d|#", row.text),
                    "bad lead " + row.key + " " + row.text,
                )
                used.add(sig)
                sets[split].append(row)
    split_check(sets.values())
    return (
        sets,
        items,
        dict(
            previous=digest(meta),
            source=sha(LENGTHS),
            sets={k: digest([vars(r) for r in part]) for k, part in sets.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--path", type=Path, default=MORE)
    p.add_argument("--journal", type=Path, default=Path("reports/contrast-length.jsonl"))
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    if a.collect:
        collect(a, examples)
    print({k: len(part) for k, part in vectors(a.path, examples).items()})
