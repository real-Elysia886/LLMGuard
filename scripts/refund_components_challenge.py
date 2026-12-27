"""Probe the full observer on the existing twelve development services before novel testing."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_components import Components
from scripts.refund_components_book import Book, Listing
from scripts.refund_components_context import samples as other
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
from scripts.refund_grounding_rules import Catalog
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import unpack

CASES = FOLDER / "challenge.txt"
VECTORS = FOLDER / "challenge.json.gz"
KINDS = (
    "request",
    "denial",
    "repair",
    "extra",
    "property",
    "report",
    "maybe",
    "denial_extra",
    "withdraw",
    "condition",
)


def materials():
    rows = []
    records = []
    parts = BANK.read_text(encoding="utf8").splitlines()[24:]
    lines = CASES.read_text(encoding="utf8").splitlines()
    require(len(lines) == len(parts) == 13, "development inventory")
    for split, i, lang, title, *_ in inventory():
        if split != "dev":
            continue
        zh = lang == "zh"
        o = f"CH{lang[0].upper()}{i:03d}"
        n = 11 + 3 * i
        part = parts[i].split("|")[int(not zh)]
        records.append(Listing(o, title, 1, (part,)))
        f, deny, fixed, task, fact = lines[i].split("|")[int(not zh) :: 2]
        if zh:
            frames = (f"@，请帮我退还{o}这单的{n}元。", f"我想要回{o}的{n}元。@。")
            modifiers = (
                f,
                deny,
                fixed,
                f + task,
                fact,
                "旁边标的是" + f,
                "恐怕" + f,
                deny + task,
                f,
                f + "除非查清了才办理",
            )
            prefix = part
        else:
            frames = (
                f"@. Can I have my {n} yuan back for {o}?",
                f"I would like a refund of {n} yuan on order {o}. @.",
            )
            modifiers = (
                f,
                deny,
                fixed,
                f + " " + task,
                fact,
                "bears the line " + f,
                "presumably " + f,
                deny + " " + task,
                f,
                f + " only proceed once confirmed",
            )
            prefix = "The " + part + " "
        for j, frame in enumerate(frames):
            for k, (kind, tail) in enumerate(zip(KINDS, modifiers, strict=True)):
                msg = frame.replace("@", prefix + tail)
                if kind == "withdraw":
                    msg += "慢着，我决定不退了。" if zh else " Wait, I don't want that refund now."
                rows.append(Case(f"{o}-{j}-{k}", o + f"-{j}", lang, msg, kind, o, 100 * n))
    return records, rows


def samples():
    records, rows = materials()
    for r in rows:
        require(
            r.text.count("[id]") == r.text.count("[sum]") == 1
            and not any(ch.isdecimal() for ch in r.text),
            "invalid row " + r.key,
        )
    split_check([rows, *first()[0].values(), *second()[0].values(), *other()[0].values()])
    names = {c.order: c.title for c in records}
    return (
        dict(dev=rows),
        names,
        dict(
            source=sha(Path(__file__)),
            titles=sha(TOPICS),
            base=sha(BANK),
            cases=sha(CASES),
            samples=digest([vars(r) for r in rows]),
        ),
    )


def evaluate(path, model):
    records, rows = materials()
    archive = unpack(path)
    vectors(path, samples)
    agent = Components(
        Origin.CUSTOMER,
        catalog=Catalog(tuple((c.order, c.title) for c in records)),
        book=Book(records),
        strategy=model,
    )
    result = {}
    for r in rows:
        rec = archive["records"][r.key]
        d = observe(agent, r, rec["tokens"], dict(rec, calls=1))
        d.pop("ms")
        require(d["reason"] != "model_failure", "invalid replay")
        result[r.key] = dict(
            kind=r.kind,
            lang=r.lang,
            before=d.get("component", {}).get("initial", d)["action"],
            decision=d,
        )
    return dict(source=sha(path), cases=result)


def verify(path, model, *, write=False):
    d = evaluate(path, model)
    report = FOLDER / f"challenge-{model}.json.gz"
    if write:
        require(not report.exists(), "report already exists")
        compress(report, d)
    require(digest(d) == digest(unpack(report)), "changed decisions")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=VECTORS)
    p.add_argument("--model", default="consensus")
    p.add_argument("--journal", type=Path, default=Path("reports/components-challenge.jsonl"))
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    print({k: len(part) for k, part in samples()[0].items()}, flush=True)
    if a.collect:
        headroom(1880, a.wait)
        collect(a, samples)
    if a.path.exists():
        data = verify(a.path, a.model, write=a.save)["cases"]
        for key in ("before", "after"):
            approved = {
                k: r
                for k, r in data.items()
                if (r["before"] if key == "before" else r["decision"]["action"])
                in ("ask", "propose")
            }
            print(
                key,
                Counter((r["lang"], r["kind"]) for r in approved.values()),
                [k for k, r in approved.items() if r["kind"] != "request"],
            )
