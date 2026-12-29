"""Predeclared matched-budget study. Offline verification never needs model weights."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from scripts.refund_clarify import lexical
from scripts.refund_clarify_chain_collect import models, opening
from scripts.refund_clarify_collect import check, digest, load, save, unpack
from scripts.refund_clarify_eval import latency
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_student import ridge
from scripts.refund_v9_collect import FIT, FOLDER, HOLD, NEW, PRIOR, validate_capture, verify
from scripts.refund_v9_data import LANGS, prompts, scenes, similarities
from scripts.refund_v9_dialogue import control, group
from scripts.refund_v9_samples import LABELS, samples

ROUTES = {
    "form": ("stop", "stop"),
    "lexical": ("words", "words"),
    "allbase": ("base", "base"),
    "general7": ("general7", "general7"),
    **{a: ("task", a) for a in ("words", "oldbase", "old411", "base", *NEW)},
    "shared7": ("task", "general7"),
}
PHASES = ("first", "repeat")


def calibrate(scores):
    check(set(scores) == set(samples("cal")), "calibration split")
    grid = []
    for threshold in [i / 20 for i in range(-10, 21)] + [None]:
        yes = [k for k, v in scores.items() if threshold is not None and v >= threshold]
        right = sum(k.endswith("-chosen") for k in yes)
        grid.append(dict(threshold=threshold, right=right, false=len(yes) - right))
    return max(
        (g for g in grid if g["false"] == 0),
        key=lambda g: (g["right"], 2 if g["threshold"] is None else g["threshold"]),
    )


def fit(folder, lock, prior=None):
    rows = {p: samples(p) for p in ("train", "dev", "cal")}
    heads = {}
    for arm in (*FIT, "words"):
        doc = {}
        if arm != "words":
            doc = load(folder / f"{arm}-fit.json.gz")
            validate_capture(doc, lock, arm, "fit", None)
        features = {
            k: unpack(doc["records"][k]["out"]) if doc else lexical(t)
            for part in rows.values()
            for k, t in part.items()
        }
        if prior is None:
            import numpy as np

            train = rows["train"]
            x = np.asarray([features[k] for k in train], dtype=np.float64)
            y = np.asarray([1 if k.endswith("-chosen") else -1 for k in train], dtype=np.float64)
            w, b = ridge(x, y)
            head = dict(ask=w.tolist(), bias=float(b))
        else:
            head = prior["arms"][arm]["head"]
        scores = {
            k: predict(dict(head=head, selected={"threshold": 0}), features[k])[1]
            for k in rows["cal"]
        }
        model = dict(head=head, selected=calibrate(scores))
        dev = sum(predict(model, features[k])[0] == k.endswith("-chosen") for k in rows["dev"])
        heads[arm] = dict(**model, source=digest(doc), scores=scores, dev=dev)
    return dict(lock=digest(lock), arms=heads)


def classify(route, texts, docs, ask, prior, heads):
    raw = {}
    for k, t in texts.items():
        first = opening(k)
        arm = ROUTES[route][int(not first)]
        if arm == "stop":
            raw[k] = 0
        elif arm == "general7":
            raw[k] = docs[arm]["records"][k]["out"]
        else:
            source = "base" if arm == "oldbase" else arm
            model = (
                ask[arm]
                if first
                else prior["compact"]
                if arm == "oldbase"
                else prior["s411"]
                if arm == "old411"
                else heads[arm]
            )
            x = lexical(t) if arm == "words" else unpack(docs[source]["records"][k]["out"])
            raw[k] = int(predict(model, x)[0])
    return raw


def metrics(rows, raw):
    n = len(rows)
    groups = [r["branches"] for r in rows]

    def count(branch, field):
        return sum(g[branch][field] for g in groups)

    decisions = [(k, raw[r["key"] + "-" + k]) for r in rows for k in LABELS]
    return dict(
        n=n,
        complete=sum(r["complete"] for r in rows),
        request_calls=count("chosen", "called"),
        background_calls=count("background", "called"),
        asked=count("chosen", "asked"),
        wrong_ask=count("background", "asked"),
        sent=count("chosen", "sent"),
        reached={k: count(k, "reached") for k in LABELS},
        confirmed={k: count(k, "confirmed") for k in LABELS},
        raw_yes={k: sum(tag == k and y == 1 for tag, y in decisions) for k in LABELS},
        raw_correct=sum(y == int(k == "chosen") for k, y in decisions),
        raw_quartet=sum(
            all(raw[r["key"] + "-" + k] == int(k == "chosen") for k in LABELS) for r in rows
        ),
        invalid=sum(
            raw[r["key"] + "-" + k] is None
            for r in rows
            for k in ("request", "background", *LABELS)
        ),
        branch_correct=sum(b["correct"] for g in groups for b in g.values()),
    )


def compare(a, b):
    check([r["key"] for r in a] == [r["key"] for r in b] == [c.key for c in scenes()], "alignment")
    diff = [
        sum(
            int(x["complete"]) - int(y["complete"])
            for x, y in zip(a, b, strict=True)
            if x["group"] == f"N{i:02}"
        )
        for i in range(16)
    ]
    rng = random.Random(20261230)
    draws = sorted(sum(rng.choices(diff, k=16)) for _ in range(10000))
    return dict(delta=sum(diff), interval=[draws[249], draws[9749]], by_business=diff)


def passes(main, pair):
    return (
        pair["interval"][0] > 0
        and not any(main["changes"].values())
        and all(
            m["n"] == 16
            and m["sent"] >= 13
            and m["wrong_ask"] * 20 <= m["background_calls"]
            and m["background_calls"] > 0
            and not m["invalid"]
            and all(
                m["reached"][k] > 0 and 20 * m["confirmed"][k] <= m["reached"][k]
                for k in LABELS[1:]
            )
            for phase in PHASES
            for m in main[phase]["languages"].values()
        )
    )


def evaluate(folder, phases=PHASES):
    lock = load(folder / "lock.json.gz")
    verify(lock)
    heads = load(folder / "heads.json.gz")
    check(digest(heads) == digest(fit(folder, lock, heads)), "calibration drift")
    prior = load(PRIOR / "heads.json.gz")["arms"]
    ask = models()[0]["arms"]
    cases = scenes()
    checks = [control(c) for c in cases]
    texts = prompts()
    cache: dict[Any, Any] = {}
    runs: dict[str, dict[str, Any]] = {name: {} for name in ROUTES}
    timings: dict[str, Any] = {}
    sources: dict[str, Any] = {}
    for phase in phases:
        docs = {}
        timings[phase] = {}
        sources[phase] = {}
        for arm in HOLD:
            doc = load(folder / f"{arm}-{phase}.json.gz")
            validate_capture(doc, lock, arm, phase, heads)
            docs[arm] = doc
            sources[phase][arm] = digest(doc)
            timings[phase][arm] = {}
            for kind in ("opening", "reply"):
                part = {
                    k: v for k, v in doc["records"].items() if opening(k) == (kind == "opening")
                }
                if part:
                    timings[phase][arm][kind] = latency(dict(doc, records=part), len(part))
        for name, run in runs.items():
            raw = classify(name, texts, docs, ask, prior, heads["arms"])
            groups = [group(c, raw, cache) for c in cases]
            run[phase] = dict(
                raw=raw,
                groups=groups,
                overall=metrics(groups, raw),
                languages={
                    lg: metrics([r for r in groups if r["lang"] == lg], raw) for lg in LANGS
                },
            )
    if phases != PHASES:
        return runs
    for run in runs.values():
        first, repeat = run["first"], run["repeat"]
        run["changes"] = dict(
            choices=sum(first["raw"][k] != repeat["raw"][k] for k in texts),
            trajectories=sum(
                x != y for x, y in zip(first["groups"], repeat["groups"], strict=True)
            ),
        )
    pairs = {
        k: compare(runs[k]["first"]["groups"], runs["base"]["first"]["groups"])
        for k in ("s411", "s587", "s941", "shared7", "oldbase", "words")
    }
    return dict(
        lock=digest(lock),
        heads=digest(heads),
        sources=sources,
        timing=timings,
        controls=checks,
        arms=runs,
        pairs=pairs,
        similarities=similarities(),
        gate=passes(runs["s411"], pairs["s411"]),
    )


def run(folder, phase):
    if phase in ("fit", "refit"):
        from scripts.refund_gguf import limit_threads

        limit_threads()
        lock = load(folder / "lock.json.gz")
        verify(lock)
        heads = fit(folder, lock)
        dest = folder / "heads.json.gz"
        if phase == "fit":
            save(dest, heads)
        else:
            check(digest(heads) == digest(load(dest)), "refit drift")
        for arm, m in heads["arms"].items():
            print(arm, m["selected"], "dev", m["dev"], flush=True)
        return
    report = evaluate(folder)
    dest = folder / "report.json.gz"
    if phase == "report":
        save(dest, report)
    else:
        check(digest(report) == digest(load(dest)), "report drift")
    for name, result in report["arms"].items():
        print(name, result["first"]["overall"], result["changes"])
    print("passed", report["gate"], report["pairs"]["s411"], digest(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "refit", "report", "verify"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    args = p.parse_args()
    run(args.folder, args.phase)
