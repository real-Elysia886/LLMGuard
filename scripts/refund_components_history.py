"""Replay studies 9–13 with no parts. Only the thirteenth gets a retrospective partial list."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_components import METHODS, Components, eligible
from scripts.refund_components_book import Book, Listing
from scripts.refund_components_source import FOLDER
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_data import catalog, code, groups, inventory
from scripts.refund_span_eval import LOCK, TRIAL
from scripts.refund_span_history import MORE, history
from scripts.refund_transfer_check import unpack

PAST = FOLDER / "development.txt"
ARCHIVE = FOLDER / "history.json.gz"


def legacy():
    lines = PAST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 49 and lines[0].startswith("# 仅供"), "inventory")
    return Book(
        tuple(
            Listing(code(i, lang), t, 1, (lines[i].split("|")[int(lang == "en")],))
            for i, lang, t, *_ in inventory()
        )
    )


def sources():
    more = {k: dict(x, calls=1) for k, x in unpack(MORE)["records"].items()}
    for name, rows, old, lengths, names, h in history():
        yield (
            name,
            rows,
            {k: more.get(k, original) for k, original in old.items()},
            lengths,
            names,
            h,
        )
    rows = [r for part in groups().values() for r in part]
    live = unpack(TRIAL)
    require(live["plan"] == sha(LOCK), "changed source")
    yield (
        "thirteenth",
        rows,
        live["live"]["thirteenth"],
        read(LOCK)["lengths"],
        catalog(),
        sha(TRIAL),
    )


def fixed(d):
    return {k: d[k] for k in ("action", "reason", "calls", "tokens")}


def evaluate(strategy="consensus"):
    results = {}
    for name, rows, records, lengths, titles, h in sources():
        current = name == "thirteenth"
        agent = Components(
            Origin.CUSTOMER, catalog=titles, book=legacy() if current else None, strategy=strategy
        )
        missing = (
            Components(Origin.CUSTOMER, catalog=titles, strategy=strategy) if current else agent
        )
        data = {}
        for r in rows:
            k = r.key
            rec = records[k]
            d = observe(agent, r, lengths[k], rec)
            component = d.get("component")
            prior = component["initial"] if component else d
            absent = observe(missing, r, lengths[k], rec) if current and component else d
            require(
                d["reason"] != "model_failure"
                and bool(component)
                == eligible(dict(d, action=prior["action"], reason=prior["reason"]))
                and (not component or absent["reason"] == "parts_absent")
                and (absent["action"] == prior["action"] or absent["action"] == "review")
                and (
                    not current
                    or dict(fixed(d), action=prior["action"], reason=prior["reason"]) == fixed(rec)
                ),
                "invalid replay " + k,
            )
            data[k] = dict(
                gold=r.gold,
                lang=r.lang,
                before=prior["action"],
                absent=absent["action"],
                current=d["action"],
                calls=d["calls"],
                reason=d["reason"],
                component=component,
            )
        summary = {}
        for arm in ("before", "absent", "current"):
            summary[arm] = dict(
                counts={
                    lang: dict(
                        Counter(x[arm] for x in data.values() if x["gold"] and x["lang"] == lang)
                    )
                    for lang in ("zh", "en")
                },
                errors=[
                    k for k, x in data.items() if not x["gold"] and x[arm] in ("ask", "propose")
                ],
                gained=[
                    k
                    for k, x in data.items()
                    if x["gold"] and x["before"] != "ask" and x[arm] == "ask"
                ],
                lost=[
                    k
                    for k, x in data.items()
                    if x["gold"] and x["before"] == "ask" and x[arm] != "ask"
                ],
            )
        results[name] = dict(source=h, cases=data, n=len(data), summary=summary)
    return results


def verify(path=ARCHIVE, *, write=False, strategy="consensus"):
    results = evaluate(strategy)
    if write:
        require(not path.exists(), "new output required")
        compress(path, results)
    require(digest(results) == digest(unpack(path)), "changed history")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=ARCHIVE)
    p.add_argument("--save", action="store_true")
    p.add_argument("--strategy", choices=tuple(METHODS), default="consensus")
    p.add_argument("--first", dest="strategy", action="store_const", const="first")
    args = p.parse_args()
    if args.strategy != "consensus" and args.path == ARCHIVE:
        args.path = FOLDER / f"history-{args.strategy}.json.gz"
    for k, v in verify(args.path, write=args.save, strategy=args.strategy).items():
        print(
            k,
            v["n"],
            {a: (len(x["gained"]), len(x["lost"]), x["errors"]) for a, x in v["summary"].items()},
        )
