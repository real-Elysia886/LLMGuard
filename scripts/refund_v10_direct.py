"""Separate short-reply discrimination from the upstream selection of refund conversations."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from scripts.refund_clarify import lexical
from scripts.refund_clarify_collect import ROOT, check, digest, load, save, unpack
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_v9_collect import PRIOR
from scripts.refund_v9_samples import LABELS
from scripts.refund_v10_collect import FOLDER
from scripts.refund_v10_data import LANGS, scenes
from scripts.refund_v10_demo import models_checked
from scripts.refund_v10_direct_collect import DIRECT, MODELS, binding, prompts, validate
from scripts.refund_v10_eval import timings
from scripts.refund_v10_live import PHASES, ROUTES

PAIRS = (
    ("base", "oldbase"),
    ("s411", "base"),
    ("s587", "base"),
    ("s941", "base"),
    ("task", "base"),
    ("task", "general7"),
    ("base", "general7"),
)


def correct(key, value):
    return type(value) is int and value == int(key.endswith("-chosen"))


def summarize(raw, common, near):
    def subset(keys):
        return dict(n=len(keys), right=sum(correct(k, raw[k]) for k in keys))

    groups = {
        c.key: all(correct(c.key + "-" + k, raw[c.key + "-" + k]) for k in LABELS) for c in scenes()
    }
    return dict(
        all=subset(raw),
        common=subset(common),
        omitted=subset(raw.keys() - common),
        near=subset(near),
        other=subset(raw.keys() - near),
        classes={k: subset([i for i in raw if i.endswith("-" + k)]) for k in LABELS},
        languages={lg: subset([i for i in raw if i.split("-")[1] == lg]) for lg in LANGS},
        invalid=sum(type(v) is not int or v not in (0, 1) for v in raw.values()),
        quartets=sum(groups.values()),
        passed=[k for k, ok in groups.items() if ok],
    )


def paired(a, b):
    """One cluster is a business with three languages. Never resample individual turns."""
    check(a.keys() == b.keys(), "unpaired replies")
    win = {k for k in a if a[k] and not b[k]}
    loss = {k for k in a if b[k] and not a[k]}
    groups = sorted({c.group for c in scenes()})
    diff = [
        sum(int(k in win) - int(k in loss) for k in a if k.split("-")[0] == group)
        for group in groups
    ]
    check(len(diff) == 12 and sum(diff) == len(win) - len(loss), "paired business")
    rng = random.Random(20261231)
    draws = sorted(sum(rng.choices(diff, k=12)) for _ in range(10000))
    return dict(
        gain=len(win),
        loss=len(loss),
        delta=sum(diff),
        interval=[draws[249], draws[9749]],
        by_business=diff,
    )


def compare(arms):
    items = {n: {k: correct(k, v) for k, v in a["raw"].items()} for n, a in arms.items()}
    groups = {n: {c.key: c.key in a["passed"] for c in scenes()} for n, a in arms.items()}
    return {
        f"{a}-{b}": dict(items=paired(items[a], items[b]), quartets=paired(groups[a], groups[b]))
        for a, b in PAIRS
    }


def reached(phase, original):
    reached_by_route = {}
    for route, (_, second) in ROUTES.items():
        doc = load(FOLDER / f"{route}-{phase}.json.gz")
        check(digest(doc) == original["arms"][route]["source"], "original source")
        actual = {}
        for key, row in doc["rows"].items():
            if len(row["calls"]) == 2:
                call = row["calls"][1]
                check(call["model"] == second, "original reader")
                actual[key] = call["value"]
        reached_by_route[route] = actual
    common = set.intersection(*(set(rows) for rows in reached_by_route.values()))
    check(sorted(common) == original["common"]["double"], "common subset")
    return reached_by_route, common


def evaluate(folder):
    lock, heads, original = models_checked()
    study = binding(lock, heads, original)
    prior = load(PRIOR / "heads.json.gz")["arms"]["compact"]
    near = {k for k, (ratio, _) in original["similarity"].items() if ratio >= 0.70}
    runs = {}
    for phase in PHASES:
        existing, common = reached(phase, original["results"][phase])
        texts = prompts(phase)
        check(texts.keys() == original["similarity"].keys() and common <= texts.keys(), "scope")
        arms = {}
        for name in MODELS:
            doc = load(folder / f"{name}-{phase}.json.gz")
            validate(doc, study, name, phase, lock, heads)
            rows = {k: v["observation"] for k, v in doc["rows"].items()}
            raw = {k: v["value"] for k, v in rows.items()}
            arms[name] = dict(
                source=digest(doc),
                raw=raw,
                timing=timings(v["ms"] for v in rows.values()),
                **summarize(raw, common, near),
            )
            if name == "base":
                old = {k: int(predict(prior, unpack(r["out"]))[0]) for k, r in rows.items()}
                arms["oldbase"] = dict(raw=old, **summarize(old, common, near))
        words = {k: int(predict(heads[1]["words"], lexical(t))[0]) for k, t in texts.items()}
        stop = dict.fromkeys(texts, 0)
        for label, scores in (("words", words), ("stop", stop)):
            arms[label] = dict(raw=scores, **summarize(scores, common, near))
        agreement = {}
        for route, observed in existing.items():
            direct = arms[ROUTES[route][1]]["raw"]
            changed = sorted(k for k, v in observed.items() if direct[k] != v)
            agreement[route] = dict(n=len(observed), changed=changed)
        runs[phase] = dict(
            arms=arms, common=sorted(common), agreement=agreement, pairs=compare(arms)
        )
    changes = {
        name: sorted(
            k for k, value in arm["raw"].items() if value != runs["repeat"]["arms"][name]["raw"][k]
        )
        for name, arm in runs["first"]["arms"].items()
    }
    return dict(study=study, runs=runs, changes=changes, near=sorted(near))


def export_rows(report):
    for phase, result in report["runs"].items():
        for key, masked in prompts(phase).items():
            group, lang, kind = key.split("-")
            row = dict(
                phase=phase,
                business=group,
                language=lang,
                kind=kind,
                text=masked,
                target=int(kind == "chosen"),
                common=key in result["common"],
                near=key in report["near"],
            )
            yield {**row, **{name: arm["raw"][key] for name, arm in result["arms"].items()}}


def checked(folder=DIRECT):
    report = evaluate(folder)
    check(digest(load(folder / "report.json.gz")) == digest(report), "supplement drift")
    return report


def write_csv(report, path):
    rows = list(export_rows(report))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("report", "verify", "export"))
    p.add_argument("--folder", type=Path, default=DIRECT)
    p.add_argument("--output", type=Path, default=ROOT / "output/amount-v10/v10-direct.csv")
    args = p.parse_args()
    if args.action == "report":
        report = evaluate(args.folder)
        save(args.folder / "report.json.gz", report)
    else:
        report = checked(args.folder)
    if args.action == "export":
        write_csv(report, args.output)
    for name, s in report["runs"]["first"]["arms"].items():
        print(name, s["all"], s["quartets"], s["omitted"], len(report["changes"][name]))
    print("Post-study diagnostic only", digest(report))


if __name__ == "__main__":
    main()
