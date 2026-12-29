"""Frozen binary head comparison and replay of five matched speaker variants."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.refund_clarify import OPTIONS, lexical
from scripts.refund_clarify_collect import DATA, check, digest, load, save, unpack
from scripts.refund_clarify_data import LABELS, LANGS
from scripts.refund_clarify_eval import REPLIES, latency, observe, results
from scripts.refund_clarify_roles import ROLES, split_rows
from scripts.refund_clarify_roles_collect import FOLDER, Q8, READERS, validate_lock, validate_trial
from scripts.refund_student import ridge

LEARNED = ("words", *Q8)
VARIANTS = ("frozen", *LEARNED, "general7")


def features(c, doc):
    return unpack(doc["records"][c.key]["out"]) if doc else lexical(c.visible())


def logit(head, x):
    result = math.fsum(i * j for i, j in zip(head["ask"], x, strict=True)) + head["bias"]
    check(math.isfinite(result), "score")
    return round(result, 8)


def calibrate(dev, scores, records):
    check(len(dev) == len(scores) and all(records[c.key]["part"] == "dev" for c in dev), "dev only")
    negatives = Counter(c.lang for c in dev if c.expected == "stop")
    grid: list[dict[str, Any]] = []
    for value in [i / 20 for i in range(-10, 21)] + [None]:
        right = 0
        false = Counter(dict.fromkeys(LANGS, 0))
        for c, score in zip(dev, scores, strict=True):
            if value is None or score < value or records[c.key]["field"] is None:
                continue
            if c.expected == "stop":
                false[c.lang] += 1
            elif c.expected == records[c.key]["field"]:
                right += 1
        grid.append(
            dict(
                threshold=value,
                right=right,
                false=dict(false),
                feasible=all(20 * false[k] <= negatives[k] for k in LANGS),
            )
        )
    best = max(
        (g for g in grid if g["feasible"]),
        key=lambda r: (
            r["right"],
            -sum(r["false"].values()),
            2 if r["threshold"] is None else r["threshold"],
        ),
    )
    return best, grid


def learn(folder: Path, lock: dict[str, Any], old=None):
    train = split_rows("train")
    dev = split_rows("dev")
    check(all(lock["records"][c.key]["part"] == "train" for c in train), "training only")
    heads: dict[str, Any] = dict(lock=digest(lock), arms={})
    for arm in LEARNED:
        doc = {}
        if arm in Q8:
            doc = load(folder / f"{arm}-fit.json.gz")
            validate_trial(doc, lock, "fit", arm)
        if old is None:
            import numpy as np

            x = np.asarray([features(c, doc) for c in train], dtype=np.float64)
            y = np.asarray([1 if c.expected in LABELS else -1 for c in train], dtype=np.float64)
            w, b = ridge(x, y)
            head = dict(ask=w.tolist(), bias=float(b))
        else:
            head = old["arms"][arm]["head"]
        scores = [logit(head, features(c, doc)) for c in dev]
        chosen, grid = calibrate(dev, scores, lock["records"])
        heads["arms"][arm] = dict(head=head, selected=chosen, grid=grid, source=digest(doc))
        print(arm, chosen, flush=True)
    return heads


def grouped(rows):
    grouped_hits: dict[str, dict[str, bool]] = {}
    for r in rows:
        group, role = r["key"].rsplit("-", 1)
        cell = grouped_hits.setdefault(group, {})
        check(role not in cell, "repeated role")
        cell[role] = r["actual"] == r["expected"]
    return grouped_hits


def matched(rows):
    cells = grouped(rows)
    names = (*ROLES, "plain", "background")
    check(all(set(c) == set(names) for c in cells.values()), "incomplete group")
    correct = {role: sum(c[role] for c in cells.values()) for role in names}
    return dict(
        n=len(cells),
        correct=correct,
        triples=sum(all(c[r] for r in ROLES) for c in cells.values()),
        ordinary=sum(c["plain"] and c["background"] for c in cells.values()),
        all_five=sum(all(c.values()) for c in cells.values()),
    )


def paired_triples(rows, reference):
    check([r["key"] for r in rows] == [r["key"] for r in reference], "unaligned roles")
    delta = []
    by_group = {}
    for name in sorted({r["group"] for r in rows}):
        a, b = [
            matched([r for r in pool if r["group"] == name])["triples"]
            for pool in (rows, reference)
        ]
        by_group[name] = a - b
        delta.append(a - b)
    rng = random.Random(20261228)
    boot = sorted(sum(rng.choices(delta, k=len(delta))) for _ in range(10000))
    return dict(delta=sum(delta), interval=[boot[249], boot[9749]], groups=by_group)


def passes(summary, reference, comparison):
    s = summary["overall"]
    m = summary["matched"]
    return (
        comparison["interval"][0] > 0
        and m["triples"] * 5 >= 4 * m["n"]
        and 20 * (reference["matched"]["ordinary"] - m["ordinary"]) <= m["n"]
        and all(
            r["right"] * 5 >= 4 * r["pos"] and r["false"] * 20 <= r["neg"]
            for r in summary["by_lang"].values()
        )
        and not s["wrong_tool"]
        and not s["wrong_lookup"]
        and not s["bad_stops"]
        and not s["invalid"]
        and s["recovered"] == s["right"]
        and s["negative_turns"] == 4 * s["right"]
    )


def evaluate(folder: Path, spec: dict[str, Any], heads: dict[str, Any]):
    check(digest(learn(folder, spec, heads)) == digest(heads), "calibration drift")
    old = load(DATA / "heads.json.gz")["arms"]["task"]
    trial = {}
    for arm in READERS:
        doc = load(folder / f"{arm}-hold.json.gz")
        validate_trial(doc, spec, "hold", arm, heads)
        trial[arm] = doc
    held = split_rows("hold")
    # Cache only the deterministic replay of an identical decision on an identical ticket.
    # The model observations and each distinct response branch stay separate.
    outcomes: dict[tuple[str, int | None], Any] = {}
    output: dict[str, Any] = dict(lock=digest(spec), heads=digest(heads), arms={})
    for arm in VARIANTS:
        doc = trial.get("task" if arm == "frozen" else arm, {})
        model = old if arm == "frozen" else heads["arms"].get(arm)
        rows = []
        raw_five = 0
        for c in held:
            field = spec["records"][c.key]["field"]
            opt = score = choice = None
            if field:
                if model:
                    score = logit(model["head"], features(c, doc))
                    cut = model["selected"]["threshold"]
                    opt = int(cut is not None and score >= cut)
                else:
                    opt = doc["records"][c.key]["out"]
                    raw_five += int(opt is not None and OPTIONS[opt] == c.expected)
                choice = OPTIONS.index(field) if opt else opt
            token = (c.key, choice)
            if token not in outcomes:
                state = observe(c, "general", choice)
                check(state["called"] == bool(field), "host drift")
                replies = {}
                if state["actual"] in LABELS and state["actual"] == c.expected:
                    replies = {
                        style: observe(c, "general", choice, follow=style) for style in REPLIES
                    }
                outcomes[token] = dict(**state, replies=replies)
            # Source position is a reporting stratum only. The template cycles
            # prefix/suffix by business, language and missing field.
            suffix = (
                int(c.group.rsplit("-", 1)[1]) + LANGS.index(c.lang) + LABELS.index(c.family)
            ) % 2
            rows.append(
                dict(
                    key=c.key,
                    group=c.group,
                    lang=c.lang,
                    family=c.family,
                    expected=c.expected,
                    score=score,
                    raw=opt,
                    choice=choice,
                    position="suffix" if suffix else "prefix",
                    **outcomes[token],
                )
            )
        overall = results(rows)
        # "choice" includes host field data. Measure model accuracy before assignment.
        overall.pop("raw_correct")
        overall["binary_correct"] = sum(
            x["raw"] is not None and bool(x["raw"]) == (x["expected"] in LABELS) for x in rows
        )
        by_lang = {lang: results([r for r in rows if r["lang"] == lang]) for lang in LANGS}
        for item in by_lang.values():
            item.pop("raw_correct")
        summary = dict(
            overall=overall,
            by_lang=by_lang,
            matched=matched(rows),
            by_position={
                p: matched([r for r in rows if r["position"] == p]) for p in ("prefix", "suffix")
            },
            by_language_groups={k: matched([r for r in rows if r["lang"] == k]) for k in LANGS},
            raw_five=raw_five if arm == "general7" else None,
            source=digest(doc),
            timing=latency(doc, len(rows)) if doc else None,
        )
        output["arms"][arm] = dict(summary=summary, rows=rows)
        print(arm, summary["matched"], overall, flush=True)
    arms = output["arms"]
    for name in ("frozen", "task", "base", "words", "general7"):
        output["vs_" + name] = paired_triples(arms["role"]["rows"], arms[name]["rows"])
    output["gate"] = passes(arms["role"]["summary"], arms["frozen"]["summary"], output["vs_task"])
    print(output["vs_task"], "gate", output["gate"])
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", nargs="?", default="verify", choices=("fit", "refit", "report", "verify")
    )
    p.add_argument("--folder", type=Path, default=FOLDER)
    args = p.parse_args()
    folder = args.folder
    spec = load(folder / "lock.json.gz")
    validate_lock(spec)
    path = folder / "heads.json.gz"
    if args.mode == "fit":
        save(path, learn(folder, spec))
        return
    heads = load(path)
    if args.mode == "refit":
        import numpy as np

        again = learn(folder, spec)
        for k, a in heads["arms"].items():
            b = again["arms"][k]
            check(a["grid"] == b["grid"] and a["selected"] == b["selected"], "dev drift")
            for key in ("ask", "bias"):
                check(
                    np.allclose(a["head"][key], b["head"][key], rtol=1e-9, atol=1e-10),
                    "coefficient drift",
                )
        print("Verified refit")
        return
    report = evaluate(folder, spec, heads)
    target = folder / "report.json.gz"
    if args.mode == "report":
        save(target, report)
    check(digest(load(target)) == digest(report), "report drift")


if __name__ == "__main__":
    main()
