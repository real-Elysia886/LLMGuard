"""Replay and score every contrast. Accuracy requires a valid output, even on stops."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.refund_clarify_collect import check, digest, load, save, unpack
from scripts.refund_clarify_eval import latency
from scripts.refund_clarify_reference import PROMPTS, advise, exchanges, ordinal
from scripts.refund_clarify_reference_collect import (
    ENCODERS,
    FOLDER,
    READERS,
    validate,
    verify_lock,
)
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_student import ridge

HEADS = {"base_action": "base", "base_slot": "base", "action": "action", "slot": "slot"}
ARMS = (*HEADS, "general_action", "general_slot", "rule")


def fit(folder, lock, prior=None):
    result: dict[str, Any] = dict(lock=digest(lock), sources={}, heads={})
    train, dev = exchanges("train"), exchanges("dev")
    check(
        len(train) == 192 and len(dev) == 48 and all(c.group.startswith("train-") for c in train),
        "training scope",
    )
    for encoder in ENCODERS:
        data = load(folder / f"{encoder}-fit.json.gz")
        validate(data, lock, encoder, "fit")
        result["sources"][encoder] = digest(data)
        x = [unpack(data["records"][c.key]["out"]) for c in train]
        for name, source in HEADS.items():
            if encoder != source:
                continue
            slot = name.endswith("slot")
            if prior is None:
                import numpy as np

                targets = [1 if (r.refers_first if slot else r.positive) else -1 for r in train]
                w, b = ridge(np.asarray(x, dtype=np.float64), np.asarray(targets, dtype=np.float64))
                head = dict(ask=w.tolist(), bias=float(b))
            else:
                head = prior["heads"][name]["head"]
            scores = [logit(head, unpack(data["records"][c.key]["out"])) for c in dev]
            hits = [
                advise(c.first_refund, int(s >= 0), selector=slot) == c.positive
                for c, s in zip(dev, scores, strict=True)
            ]
            result["heads"][name] = dict(head=head, dev=scores, correct=sum(hits))
    return result


def grouped(rows, field, width):
    groups: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r["correct"])
    check(all(len(v) == width for v in groups.values()), "partial contrast")
    return {k: all(v) for k, v in groups.items()}


def metrics(rows):
    quartets = grouped(rows, "unit", 4)
    suffix = grouped(rows, "answer_pair", 2)
    question = grouped(rows, "prompt_pair", 2)
    return dict(
        n=len(rows),
        correct=sum(r["correct"] for r in rows),
        pos=sum(r["positive"] for r in rows),
        right=sum(r["positive"] and r["confirm"] for r in rows),
        false=sum(not r["positive"] and r["confirm"] for r in rows),
        invalid=sum(r["raw"] is None for r in rows),
        same_answer=sum(suffix.values()),
        same_question=sum(question.values()),
        quartets=sum(quartets.values()),
    )


def trial(arm, heads, data):
    slot = arm.endswith("slot") or arm == "rule"
    rows = []
    for c in exchanges("hold"):
        score = None
        if arm == "rule":
            choice = ordinal(c.reply)
        else:
            out = data["records"][c.key]["out"]
            if arm in HEADS:
                score = logit(heads["heads"][arm]["head"], unpack(out))
                choice = int(score >= 0)
            else:
                choice = out
        confirm = advise(c.first_refund, choice, selector=slot)
        rows.append(
            dict(
                key=c.key,
                unit=c.unit,
                group=c.group,
                lang=c.lang,
                answer_pair=c.unit + str(int(c.refers_first)),
                prompt_pair=c.unit + str(int(c.first_refund)),
                raw=choice,
                score=score,
                confirm=confirm,
                positive=c.positive,
                correct=choice is not None and confirm == c.positive,
            )
        )
    return dict(
        rows=rows,
        overall=metrics(rows),
        by_lang={lang: metrics([r for r in rows if r["lang"] == lang]) for lang in PROMPTS},
        source=digest(data),
        timing=latency(data, len(rows)) if data else None,
    )


def paired(a, b):
    left, right = (grouped(x["rows"], "unit", 4) for x in (a, b))
    check(left.keys() == right.keys() and len(left) == 36, "mismatched groups")
    differences: Counter[str] = Counter()
    for key in sorted(left):
        differences[key.rsplit("-", 2)[0]] += int(left[key]) - int(right[key])
    check(len(differences) == 12, "wrong domain count")
    values = list(differences.values())
    rng = random.Random(20261228)
    draws = sorted(sum(rng.choices(values, k=12)) for _ in range(10000))
    return dict(delta=sum(values), interval=[draws[249], draws[9749]], by_group=dict(differences))


def passes(arm, comparison):
    if comparison["interval"][0] <= 0 or arm["changes"]["confirm"]:
        return False
    for phase in ("first", "repeat"):
        languages = arm[phase]["by_lang"]
        if set(languages) != set(PROMPTS):
            return False
        for m in languages.values():
            if (
                m["n"] != 48
                or m["pos"] != 24
                or m["invalid"]
                or m["right"] * 5 < 96
                or m["false"] * 20 > 24
            ):
                return False
    return True


def evaluate(folder, lock, heads):
    check(digest(fit(folder, lock, heads)) == digest(heads), "calibration drift")
    docs = {}
    for phase in ("first", "repeat"):
        for arm in READERS:
            d = load(folder / f"{arm}-{phase}.json.gz")
            validate(d, lock, arm, phase, heads)
            docs[(phase, arm)] = d
    arms = {}
    for arm in ARMS:
        a: dict[str, Any] = {}
        for phase in ("first",) if arm == "rule" else ("first", "repeat"):
            data = docs[phase, HEADS.get(arm, arm)] if arm != "rule" else None
            a[phase] = trial(arm, heads, data)
        if "repeat" in a:
            aligned = list(zip(a["first"]["rows"], a["repeat"]["rows"], strict=True))
            check(all(x["key"] == y["key"] for x, y in aligned), "pairing drift")
            a["changes"] = {
                k: sum(x[k] != y[k] for x, y in aligned) for k in ("raw", "confirm", "correct")
            }
        arms[arm] = a
        print(arm, a["first"]["overall"], a.get("changes"))
    contrasts = [
        ("slot", "action"),
        ("slot", "base_slot"),
        ("action", "base_action"),
        ("base_slot", "base_action"),
        ("general_slot", "general_action"),
        ("slot", "general_slot"),
    ]
    pairs = {a + "_vs_" + b: paired(arms[a]["first"], arms[b]["first"]) for a, b in contrasts}
    ok = passes(arms["slot"], pairs["slot_vs_action"])
    print("primary", pairs["slot_vs_action"], "passed", ok)
    return dict(lock=digest(lock), heads=digest(heads), arms=arms, paired=pairs, gate=ok)


def run(folder: Path, mode: str):
    lock = load(folder / "lock.json.gz")
    verify_lock(lock)
    path = folder / "heads.json.gz"
    if mode == "fit":
        current = fit(folder, lock)
        save(path, current)
        print({k: r["correct"] for k, r in current["heads"].items()}, "dev /48")
        return
    frozen = load(path)
    if mode == "refit":
        import numpy as np

        again = fit(folder, lock)
        check(digest(fit(folder, lock, frozen)) == digest(frozen), "source drift")
        for name, arm in again["heads"].items():
            saved = frozen["heads"][name]
            check(arm["dev"] == saved["dev"], "dev drift")
            for key in ("ask", "bias"):
                check(
                    np.allclose(arm["head"][key], saved["head"][key], rtol=1e-9, atol=1e-10),
                    "refit drift",
                )
        print("Verified reference refit")
        return
    report = evaluate(folder, lock, frozen)
    dest = folder / "report.json.gz"
    if mode == "report":
        save(dest, report)
    check(digest(report) == digest(load(dest)), "reference report drift")
    print("Verified", digest(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", nargs="?", default="verify", choices=("fit", "refit", "report", "verify")
    )
    p.add_argument("--folder", type=Path, default=FOLDER)
    args = p.parse_args()
    run(args.folder, args.mode)
