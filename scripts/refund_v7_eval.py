"""Score every reachable transition. Offline verification only needs captured observations."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.refund_clarify import lexical
from scripts.refund_clarify_chain_collect import models, opening
from scripts.refund_clarify_chain_eval import controls, group, metrics
from scripts.refund_clarify_collect import check, digest, load, save, unpack
from scripts.refund_clarify_eval import latency
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_student import ridge
from scripts.refund_v7_collect import FIT, FOLDER, HOLD, NEW, validate_capture, verify
from scripts.refund_v7_data import LANGS, compact, samples, scenes

ROUTES = {
    "form": ("stop", "stop"),
    "words": ("task", "words"),
    "base_both": ("base", "full"),
    "base_short": ("base", "s411"),
    "full": ("task", "full"),
    "previous": ("task", "reply"),
    "compact": ("task", "compact"),
    **{a: ("task", a) for a in NEW},
    "general7": ("general7", "general7"),
    "shared7": ("task", "general7"),
}


def calibrate(scores):
    check(len(scores) == 36 and all(k.startswith("cal") for k in scores), "calibration only")
    grid = []
    for threshold in [i / 20 for i in range(-10, 21)] + [None]:
        yes = [k for k, s in scores.items() if threshold is not None and s >= threshold]
        right = sum(k.endswith("-chosen") for k in yes)
        grid.append(dict(threshold=threshold, right=right, false=len(yes) - right))
    return max(
        (g for g in grid if not g["false"]),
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
            k: unpack(doc["records"][k]["out"]) if doc else lexical(compact(t))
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
        scores = {k: logit(head, features[k]) for k in rows["cal"]}
        choice = calibrate(scores)
        model = dict(head=head, selected=choice)
        dev = sum(predict(model, features[k])[0] == k.endswith("-chosen") for k in rows["dev"])
        heads[arm] = dict(**model, source=digest(doc), scores=scores, dev=dev)
    return dict(lock=digest(lock), arms=heads)


def choices(route, docs, prior, heads, texts):
    answers = {}
    for k, text in texts.items():
        step = int(not opening(k))
        arm = ROUTES[route][step]
        if arm == "stop":
            answers[k] = 0
        elif arm == "general7":
            answers[k] = docs[arm]["records"][k]["out"]
        else:
            source = "base" if arm == "full" else arm
            model = (prior[step] if arm in ("reply", "task", "base") else heads)["arms"][arm]
            vector = (
                lexical(compact(text))
                if arm == "words"
                else unpack(docs[source]["records"][k]["out"])
            )
            answers[k] = int(predict(model, vector)[0])
    return answers


def compare(a, b):
    delta: Counter[str] = Counter()
    for x, y in zip(a, b, strict=True):
        check(x["key"] == y["key"], "alignment")
        delta[x["group"]] += int(x["complete"]) - int(y["complete"])
    check(len(delta) == 20, "business count")
    rng = random.Random(20261228)
    values = list(delta.values())
    draws = sorted(sum(rng.choices(values, k=20)) for _ in range(10000))
    return dict(delta=sum(values), interval=[draws[249], draws[9749]], by_business=dict(delta))


def passes(arm, pair):
    return (
        pair["interval"][0] > 0
        and not any(arm["changes"].values())
        and all(
            m["n"] == 20
            and m["sent"] >= 16
            and m["wrong_ask"] <= 1
            and m["false"] * 20 <= m["asked"]
            and not m["invalid"]
            for phase in ("first", "repeat")
            for m in (arm[phase]["languages"][lang] for lang in LANGS)
        )
    )


def evaluate(folder):
    lock = load(folder / "lock.json.gz")
    verify(lock)
    heads = load(folder / "heads.json.gz")
    check(digest(heads) == digest(fit(folder, lock, heads)), "calibration drift")
    prior = models()
    cases = scenes("hold")
    texts = samples("hold")
    checks = {c.key: controls(c) for c in cases}
    results: dict[str, dict[str, Any]] = {name: {} for name in ROUTES}
    timings: dict[str, dict[str, Any]] = {}
    cache = {}
    sources = {}
    for phase in ("first", "repeat"):
        docs = {}
        timings[phase] = {}
        for name in HOLD:
            d = load(folder / f"{name}-{phase}.json.gz")
            validate_capture(d, lock, name, phase, heads)
            sources[name + "-" + phase] = digest(d)
            docs[name] = d
            timing = {}
            for flag, title in ((True, "open"), (False, "answer")):
                rows = {k: r for k, r in d["records"].items() if opening(k) == flag}
                if rows:
                    timing[title] = latency(dict(d, records=rows), len(rows))
            timings[phase][name] = timing
        for name in ROUTES:
            picks = choices(name, docs, prior, heads, texts)
            groups = []
            for c in cases:
                subset = {k: v for k, v in picks.items() if k.startswith(c.key + "-")}
                sig = (c.key, tuple(subset.items()))
                # Identical actions on the same scene share a deterministic ledger replay.
                if sig not in cache:
                    cache[sig] = group(c, picks, texts)
                groups.append(cache[sig])
            lang = {
                code: metrics([g for g in groups if g["lang"] == code], picks) for code in LANGS
            }
            overall = metrics(groups, picks)
            for m in (overall, *lang.values()):
                # The no-reader baseline uses constant decisions, never a service.
                m["inferences"] = 0 if name == "form" else m["actual"]
                m["service_calls"] = m["inferences"] - (2 * m["asked"] if name == "words" else 0)
            results[name][phase] = dict(raw=picks, groups=groups, overall=overall, languages=lang)
    for arm in results.values():
        a, b = arm["first"], arm["repeat"]
        arm["changes"] = dict(
            raw=sum(v != b["raw"][k] for k, v in a["raw"].items()),
            groups=sum(x != y for x, y in zip(a["groups"], b["groups"], strict=True)),
        )
    main = results["s411"]
    pairs = {
        k: compare(main["first"]["groups"], arm["first"]["groups"])
        for k, arm in results.items()
        if k != "s411"
    }
    return dict(
        lock=digest(lock),
        heads=digest(heads),
        sources=sources,
        controls=checks,
        arms=results,
        timing=timings,
        pairs=pairs,
        gate=passes(main, pairs["compact"]),
    )


def run(folder, phase):
    if phase in ("fit", "refit"):
        lock = load(folder / "lock.json.gz")
        verify(lock)
        heads = fit(folder, lock)
        dest = folder / "heads.json.gz"
        if phase == "fit":
            save(dest, heads)
        else:
            check(digest(load(dest)) == digest(heads), "refit drift")
        for arm, d in heads["arms"].items():
            print(arm, d["selected"], "dev", d["dev"], flush=True)
        return
    report = evaluate(folder)
    dest = folder / "report.json.gz"
    if phase == "report":
        save(dest, report)
    else:
        check(digest(load(dest)) == digest(report), "report drift")
    for k, arm in report["arms"].items():
        print(k, arm["first"]["overall"], arm["changes"])
    print("passed", report["gate"], "paired", report["pairs"]["compact"], digest(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "refit", "report", "verify"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    args = p.parse_args()
    run(args.folder, args.phase)
