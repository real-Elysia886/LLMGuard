"""Recompute choices and full SQLite paths from the live execution archives."""

from __future__ import annotations

import argparse
import math
import random
import statistics
from pathlib import Path

from scripts.refund_clarify_collect import check, digest, load, save
from scripts.refund_v9_dialogue import BRANCHES, control
from scripts.refund_v9_samples import LABELS
from scripts.refund_v10_collect import FOLDER, readers, validate_doc, verify_lock
from scripts.refund_v10_data import LANGS, proximity, scenes
from scripts.refund_v10_live import PHASES, ROUTES


def timings(ms):
    data = sorted(ms)
    n = len(data)
    return dict(
        n=n,
        p50=round(statistics.median(data), 4) if n else None,
        p95=data[math.ceil(n * 0.95) - 1] if n else None,
    )


def metrics(doc, cases):
    def trace(c, k):
        return doc["rows"][c.key + "-" + k]["trace"]

    def count(k, f):
        return sum(bool(trace(c, k)[f]) for c in cases)

    complete = [c.key for c in cases if all(trace(c, k)["correct"] for k in BRANCHES)]
    rows = [doc["rows"][c.key + "-" + k] for c in cases for k in BRANCHES]
    calls = [r for row in rows for r in row["calls"]]
    return dict(
        n=len(cases),
        complete=len(complete),
        passed=complete,
        asked=count("chosen", "asked"),
        issued=sum(trace(c, k)["asked"] for c in cases for k in BRANCHES if k != "background"),
        sent=count("chosen", "sent"),
        false_ask=count("background", "asked"),
        background=count("background", "calls"),
        reached={k: sum(k in trace(c, k)["calls"] for c in cases) for k in LABELS},
        yes={k: count(k, "confirmed") for k in LABELS},
        correct=sum(r["trace"]["correct"] for r in rows),
        calls=len(calls),
        invalid=sum(r["value"] is None for r in calls),
        tools=sum(len(r["trace"]["actions"]) for r in rows),
        call_ms=timings(r["ms"] for r in calls),
    )


def summarize(docs, cases):
    all_keys = {c.key + "-" + k for c in cases for k in BRANCHES}
    selected = {c.key + "-chosen" for c in cases}
    double = {k for k in all_keys if all(len(d["rows"][k]["calls"]) == 2 for d in docs.values())}
    sent = {k for k in selected if all(d["rows"][k]["trace"]["sent"] for d in docs.values())}
    subsets = dict(all=all_keys, selected=selected, double=double, sent=sent)
    result = {}
    for name, doc in docs.items():
        result[name] = dict(
            source=digest(doc),
            overall=metrics(doc, cases),
            languages={lg: metrics(doc, [c for c in cases if c.lang == lg]) for lg in LANGS},
            timing={
                k: timings(doc["rows"][key]["ms"] for key in keys) for k, keys in subsets.items()
            },
            startup=doc["startup"],
            peak=doc["peak"],
        )
    return dict(
        arms=result, common={k: sorted(s) for k, s in subsets.items() if k in ("double", "sent")}
    )


def compare(a, b):
    diff = [
        sum(
            int(c.key in a["passed"]) - int(c.key in b["passed"])
            for c in scenes()
            if c.group == f"P{g:02}"
        )
        for g in range(12)
    ]
    check(sum(diff) == a["complete"] - b["complete"], "pairing")
    rng = random.Random(20261231)
    draws = sorted(sum(rng.choices(diff, k=12)) for _ in range(10000))
    return dict(delta=sum(diff), interval=[draws[249], draws[9749]], business=diff)


def changes(a, b):
    check(list(a["rows"]) == list(b["rows"])[::-1], "reverse")
    changed = dict(choices=0, traces=0)
    for k, x in a["rows"].items():
        y = b["rows"][k]
        changed["traces"] += x["trace"] != y["trace"]
        changed["choices"] += [(s["model"], s["visible"], s["value"]) for s in x["calls"]] != [
            (s["model"], s["visible"], s["value"]) for s in y["calls"]
        ]
    return changed


def gates(results, pair, delta):
    data = [results[phase]["arms"]["shared"] for phase in PHASES]
    return dict(
        lower_bound=pair["interval"][0] >= -3,
        stable=not any(delta.values()),
        output=all(not a["overall"]["invalid"] for a in data),
        memory=all(
            4 * r["arms"]["shared"]["peak"] < 3 * r["arms"]["two"]["peak"] for r in results.values()
        ),
        sent=all(v["n"] == 12 and v["sent"] >= 10 for a in data for v in a["languages"].values()),
        background=all(
            a["overall"]["background"]
            and 20 * a["overall"]["false_ask"] <= a["overall"]["background"]
            for a in data
        ),
        replies=all(
            a["overall"]["reached"][k] > 0
            and 20 * a["overall"]["yes"][k] <= a["overall"]["reached"][k]
            for a in data
            for k in LABELS[1:]
        ),
    )


def evaluate(folder):
    lock = load(folder / "lock.json.gz")
    verify_lock(lock)
    heads = readers(folder, lock)
    cases = scenes()
    checks = [control(c) for c in cases]
    docs = {
        phase: {name: load(folder / f"{name}-{phase}.json.gz") for name in ROUTES}
        for phase in PHASES
    }
    for phase, series in docs.items():
        for name, doc in series.items():
            validate_doc(doc, lock, heads, name, phase)
    results = {phase: summarize(series, cases) for phase, series in docs.items()}
    changeset = {n: changes(docs["first"][n], docs["repeat"][n]) for n in ROUTES}
    first = results["first"]["arms"]
    pairs = {
        n: compare(row["overall"], first["two"]["overall"])
        for n, row in first.items()
        if n != "two"
    }
    criteria = gates(results, pairs["shared"], changeset["shared"])
    return dict(
        lock=digest(lock),
        heads=digest(heads),
        controls=checks,
        results=results,
        changes=changeset,
        pairs=pairs,
        criteria=criteria,
        gate=all(criteria.values()),
        similarity=proximity(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("report", "verify"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    args = p.parse_args()
    report = evaluate(args.folder)
    dest = args.folder / "report.json.gz"
    if args.phase == "report":
        save(dest, report)
    else:
        check(digest(report) == digest(load(dest)), "report drift")
    for k, r in report["results"]["first"]["arms"].items():
        print(k, r["overall"]["complete"], r["timing"], report["changes"][k])
    print(report["criteria"], report["pairs"]["shared"], report["gate"], digest(report))
