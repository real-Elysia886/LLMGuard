"""Development only. Collect missing historical observations once, without scoring new cases."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_contrast_eval import LOCK, TRIAL, catalog, groups
from scripts.refund_contrast_history import PAST, bind
from scripts.refund_contrast_source import collect, vectors
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import require
from scripts.refund_span import Spans, examine
from scripts.refund_span_source import FOLDER
from scripts.refund_transfer_check import unpack

MORE = FOLDER / "development.json.gz"
MOVE = ("ask", "propose")


def history():
    for name, trial, lock, cases, items, prefix in (
        *PAST,
        ("twelfth", TRIAL, LOCK, groups, None, None),
    ):
        rows = [r for part in cases().values() for r in part]
        doc = unpack(trial)
        old = doc["live"][name]
        lengths = read(lock)["lengths"]
        require(
            doc["plan"] == sha(lock) and {r.key for r in rows} == set(old) == set(lengths),
            "unbound cohort",
        )
        yield name, rows, old, lengths, bind(items, prefix) if items else catalog(), sha(trial)


def missing():
    # All missing observations at the old syntactic prefilter, prior to any new
    # segmentation, support test or model-dependent selection. No gold label.
    result = {}
    items = {}
    raw = {}
    for name, rows, old, lengths, names, h in history():
        result[name] = [r for r in rows if not old[r.key]["calls"] and examine(old[r.key])]
        for r in result[name]:
            items[r.order] = names.find(r.order)
            require(1 <= lengths[r.key] <= 128, "length")
        raw[name] = [h, digest([(vars(r), lengths[r.key]) for r in result[name]])]
    keys = [r.key for rs in result.values() for r in rs]
    require(len(set(keys)) == len(keys), "repeated key")
    return result, items, raw


def regression(model=None):
    raw = unpack(MORE)["records"]
    inventory = vectors(MORE, missing)
    records = {k: dict(v, calls=1) for k, v in raw.items()}
    result = {}
    for name, rows, old, lengths, names, source in history():
        agent = Spans(Origin.CUSTOMER, catalog=names, model=model)
        data = {}
        require(all(raw[r.key]["tokens"] == lengths[r.key] for r, _, _ in inventory[name]), "cost")
        for r in rows:
            original = old[r.key]
            rec = records.get(r.key, original)
            d = observe(agent, r, lengths[r.key], rec)
            require(d["reason"] != "model_failure", "invalid inference " + r.key)
            require(d["action"] != "propose" or original["action"] == "propose", "new proposal")
            context = d.get("span", {})
            initial = context.get("initial", d)
            data[r.key] = dict(
                positive=r.gold,
                lang=r.lang,
                old=original["action"],
                reference=initial["action"],
                now=d["action"],
                reason=d["reason"],
                calls=d["calls"],
                extra=d["calls"] - initial["calls"],
                decision=context.get("decision"),
                band=context.get("band"),
                hold=context.get("hold"),
                scores=context.get("scores"),
            )
        failure = {
            arm: [k for k, x in data.items() if not x["positive"] and x[arm] in MOVE]
            for arm in ("old", "reference", "now")
        }
        result[name] = dict(
            trial=source,
            cases=data,
            n=len(data),
            failure=failure,
            added=sorted(set(failure["now"]) - set(failure["reference"])),
            fixed=sorted(set(failure["reference"]) - set(failure["now"])),
            correct={
                a: dict(Counter(t[a] for t in data.values() if t["positive"])) for a in failure
            },
            extra=sum(x["extra"] for x in data.values()),
            lost=[
                k
                for k, t in data.items()
                if t["positive"] and t["reference"] in MOVE and t["now"] not in MOVE
            ],
            gained=[
                k
                for k, t in data.items()
                if t["positive"] and t["reference"] not in MOVE and t["now"] in MOVE
            ],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--path", type=Path, default=MORE)
    p.add_argument("--journal", type=Path, default=Path("reports/span-history.jsonl"))
    a = p.parse_args()
    print({k: len(part) for k, part in missing()[0].items()}, flush=True)
    if a.collect:
        collect(a, missing)
    if MORE.exists():
        for name, d in regression(read(a.model) if a.model else None).items():
            print(
                name,
                d["correct"],
                len(d["gained"]),
                len(d["lost"]),
                d["extra"],
                d["fixed"],
                d["added"],
                flush=True,
            )
