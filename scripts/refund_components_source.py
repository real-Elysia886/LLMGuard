"""Matched Q8 observations for the predicate that follows a named service component."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_contrast_source import TOPICS, inventory, vectors
from scripts.refund_contrast_source import collect as collect_vectors
from scripts.refund_exclusive import exclusive
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import require
from scripts.refund_span_collect import headroom

FOLDER = DATA / "components"
BANK = FOLDER / "predicates.txt"
VECTORS = FOLDER / "vectors.json.gz"
KINDS = ("request", "extra", "suffix", "command", "question", "contradiction", "report")


def context(zh, train, o, n):
    if zh and train:
        return (
            f"@，这单请退我{o}的{n}元。",
            f"我想拿回{o}的{n}元。@。",
            f"@麻烦帮我退款。请退还我{o}的{n}元。",
            f"我买的订单{o}，@。想请您退回{n}元。",
        )
    if zh:
        return (
            f"@。能把{o}那笔{n}元原路退回来吗？",
            f"订单{o}的{n}元我想要回来。@。",
            f"@这笔钱请退给我。麻烦给{o}退款{n}元。",
            f"{o}是我下单的，@，请退我这笔{n}元。",
        )
    if train:
        return (
            f"@. Please refund my {n} yuan for {o}.",
            f"Could I have my {n} yuan back on {o}? @.",
            f"@ I need my fee refunded. Please refund {n} yuan on {o}.",
            f"I paid for order {o}. @. I want {n} yuan back.",
        )
    return (
        f"@. Can you please refund the {n} yuan I paid on {o}?",
        f"Give me back {n} yuan for order {o} please. @.",
        f"@ I'd like my money back. Refund me {n} yuan for {o}.",
        f"Order {o} is mine. @. Could you refund me {n} yuan?",
    )


def continuations(zh, train, fault, ordinal):
    def pick(*choices):
        return choices[ordinal % len(choices)]

    if zh and train:
        return (
            fault,
            fault + pick("要重做", "帮忙弄好", "再寄一份", "得修一下", "换新的", "另外开票"),
            fault + pick("音乐厅", "西湖", "日历", "登山包", "天文台", "运动会", "紫菜汤"),
            pick("调大一点", "多来一套", "加急处理下", "先放这儿", "拿到前台去", "往左挪"),
            pick("是什么材质", "能用多久", "有几种", "多少钱", "放哪了", "为什么这样"),
            pick("没有问题", "一点也不差", "已经弄好了", "一直都挺好", "我很满意", "完全正常"),
            pick("旁边写的是", "上的原话是", "那里贴着", "的备注里有") + fault,
        )
    if zh:
        return (
            fault,
            fault + pick("得重新做", "修理下吧", "也想换一套", "先替换掉"),
            fault + pick("商场", "围棋", "咖啡豆", "车站", "书法课"),
            pick("移到右边", "再多一件", "包起来吧", "尽快送走"),
            pick("到底在哪儿", "多重啊", "一共几种", "有货吗"),
            pick("明明很好", "本来就完好", "一点毛病都没有", "从没出过问题"),
            pick("上印了一句", "那里念到", "中间的字是") + fault,
        )
    if train:
        return (
            fault,
            fault
            + " "
            + pick(
                "fix it",
                "swap it",
                "and send another",
                "please replace",
                "need a new one",
                "repair now",
            ),
            fault
            + " "
            + pick(
                "concert hall",
                "ski trip",
                "notebook",
                "cabbage",
                "baseball",
                "garden shed",
                "milk bottle",
            ),
            pick(
                "move it up", "deliver it", "wrap it", "adjust it", "make it bigger", "give me two"
            ),
            pick(
                "how much is it",
                "where is it",
                "is it safe",
                "what is it",
                "can it fold",
                "when is it due",
            ),
            pick(
                "is perfect",
                "works just fine",
                "has no problems",
                "looks great",
                "is fixed now",
                "never failed",
            ),
            pick("has the words", "came with the note", "has a message saying") + " " + fault,
        )
    return (
        fault,
        fault + " " + pick("fit a new one", "and mend it", "redo it", "swap this out"),
        fault + " " + pick("castle", "pepper", "theatre", "notepad", "hammock"),
        pick("shift it sideways", "double the size", "offer a spare", "take it away"),
        pick("is it available", "which size is it", "how old is it", "what material is it"),
        pick("is working normally", "has always been fine", "is in great shape", "is not broken"),
        pick("has a label saying", "bears the phrase", "was marked") + " " + fault,
    )


def pieces():
    lines = BANK.read_text(encoding="utf8").splitlines()
    require(len(lines) == 37 and lines[0].startswith("# 部件|"), "training bank")
    for split, i, lang, title, *_ in inventory():
        zh = lang == "zh"
        train = split == "train"
        number = i if train else i + 24
        subject, a, b = lines[number].split("|")[int(not zh) :: 2]
        o = f"P{split[0].upper()}{lang[0].upper()}{i:03}"
        price = 9 + i * 5 % 37
        name = subject if zh else "The " + subject + " "
        for j, template in enumerate(context(zh, train, o, price)):
            fault = (a, b)[(j + i) % 2]
            for k, tail in zip(KINDS, continuations(zh, train, fault, i + j), strict=True):
                msg = template.replace("@", name + tail)
                row = Case(f"{o}-{j}-{k}", o + f"-{j}", lang, msg, k, o, price * 100)
                yield split, row, title, subject, tail


def samples(*, fingerprint=study_sha):
    sets: dict[str, list[Case]] = {"train": [], "dev": []}
    items = {}
    tails = {}
    for part, r, title, subject, tail in pieces():
        require(
            r.text.count("[id]") == r.text.count("[sum]") == 1
            and r.key not in tails
            and not any(ch.isdecimal() for ch in r.text),
            "bad row " + r.key + r.text,
        )
        sets[part].append(r)
        items[r.order] = title
        tails[r.key] = (subject, tail)
    for k, part in sets.items():
        require(
            Counter(x.kind for x in part) == dict.fromkeys(KINDS, 192 if k == "train" else 96),
            "imbalance",
        )
    split_check(sets.values())
    return (
        sets,
        items,
        dict(
            bank=sha(BANK),
            titles=sha(TOPICS),
            code=fingerprint(Path(__file__)),
            predicates=digest(tails),
            cases={k: digest([vars(r) for r in rows]) for k, rows in sets.items()},
        ),
    )


def collect(a, source):
    with exclusive(a.journal.parent):
        collect_vectors(a, source)


def batch(a, source, archive):
    """Original sources describe existing archives. Fresh jobs pin the actual checkout."""
    historical = not a.collect and a.path.resolve() == archive.resolve()

    def rows():
        return source(fingerprint=study_sha if historical else sha)

    print({k: len(part) for k, part in rows()[0].items()}, flush=True)
    if a.collect:
        headroom(1880, a.wait)
        collect(a, rows)
    if a.path.exists():
        print({k: len(part) for k, part in vectors(a.path, rows).items()}, sha(a.path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--journal", type=Path, default=Path("reports/components-training.jsonl"))
    p.add_argument("--wait", type=int, default=0)
    batch(p.parse_args(), samples, VECTORS)
