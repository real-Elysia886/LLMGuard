"""Fit only messages eligible for a binary veto. Keep whole source sets together."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from llmguard.contrast import examples
from llmguard.probe import WEIGHT_ID, decode
from llmguard.serde import dump, write
from llmguard.utterance import (
    BUCKETS,
    CALIBRATION,
    TRAIN_SPLITS,
    bag,
    candidate,
    margin,
    mask,
    normalize,
)
from scripts.fit_utterance import COST, PENALTIES, solve
from scripts.utterance_features import corpus, fingerprint


def eligible(path: Path):
    texts, y, n = corpus()
    with gzip.open(path, "rb") as src:
        batch = json.loads(src.read(4_000_001))
    if (
        batch["schema"] != "llmguard.sentences.v1"
        or batch["weights_sha256"] != WEIGHT_ID
        or batch["pooling"] != "mean"
        or batch["corpus"] != fingerprint(texts, y, n)
        or len(batch["vectors"]) != len(texts)
    ):
        raise ValueError("mismatched features")
    index = {s: i for i, s in reversed(list(enumerate(texts)))}
    seen = set()
    rows = []
    for group, part in enumerate((*TRAIN_SPLITS, CALIBRATION)):
        for e in examples(part):
            msg = mask(e.text)
            q = candidate(e.text)
            # Only cached embeddings that precisely match the actual runtime string.
            if (
                q.reason != "check_intent"
                or msg != mask(normalize(e.text))
                or msg in seen
                or msg not in index
            ):
                continue
            i = index[msg]
            if (part == CALIBRATION) != (i >= n):
                continue
            seen.add(msg)
            label = 1 if q.proposal == e.expected else -1
            if label != y[i]:
                raise ValueError("wrong target")
            rows.append((group, i, msg, label))
    groups = np.asarray([row[0] for row in rows])
    labels = np.asarray([row[3] for row in rows])
    vectors = np.asarray([decode(batch["vectors"][i]) for _, i, _, _ in rows])
    words = np.zeros((len(rows), BUCKETS))
    for k, (_, _, s, _) in enumerate(rows):
        for j, v in bag(s).items():
            words[k, j] = v
    sha = fingerprint(
        [r[2] for r in rows], labels.tolist(), int((groups < len(TRAIN_SPLITS)).sum())
    )
    return words, vectors, labels, groups, sha


def _predict(p: dict[str, Any], x: np.ndarray) -> list[float]:
    if x.shape[1] == BUCKETS:
        return [margin(p, {int(i): float(row[i]) for i in np.flatnonzero(row)}) for row in x]
    return [margin(p, tuple(map(float, row))) for row in x]


def _stats(mask: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    wrong = int((mask & (labels < 0)).sum())
    miss = int((~mask & (labels > 0)).sum())
    return dict(
        right=int((mask & (labels > 0)).sum()), wrong=wrong, missed=miss, loss=COST * wrong + miss
    )


def _train(x: np.ndarray, y: np.ndarray, g: np.ndarray):
    n = int((g < len(TRAIN_SPLITS)).sum())
    oo = np.zeros((len(PENALTIES), n))
    for split in range(len(TRAIN_SPLITS)):
        keep = g[:n] != split
        for j, params in enumerate(solve(x[:n][keep], y[:n][keep])):
            oo[j, ~keep] = _predict(params, x[:n][~keep])
    # Select regularization and retain/veto margin using held-out source groups.
    choices = []
    for j, scores in enumerate(oo):
        for t in (i / 20 for i in range(0, 21)):
            stats = _stats(scores >= t, y[:n])
            gap = float(np.min(np.abs(scores - t)))
            choices.append(((stats["loss"], stats["wrong"], -gap, -PENALTIES[j]), j, t, stats))
    _, j, t, best = min(choices, key=lambda c: c[0])
    p = list(solve(x[:n], y[:n]))[j]
    dev = np.asarray(_predict(p, x[n:]))
    metrics = dict(cv=best, calibration=_stats(dev >= t, y[n:]))
    return p | {"threshold": t}, oo[j], dev, metrics


def fit(path: Path) -> dict[str, Any]:
    x, v, y, g, digest = eligible(path)
    n = int((g < len(TRAIN_SPLITS)).sum())
    words, ls, ld, lmetrics = _train(x, y, g)
    vector, vs, vd, vmetrics = _train(v, y, g)
    # Compare threshold pairs with the same lexical and vector heads. Lexical
    # false positives are never promoted to pay for a smaller inference budget.
    options = []
    for low in (i / 20 for i in range(-20, 1)):
        for high in (i / 20 for i in range(21) if i / 20 >= words["threshold"]):
            route = (ls >= low) & (ls < high)
            keep = (ls >= high) | (route & (vs >= vector["threshold"]))
            m = _stats(keep, y[:n])
            calls = int(route.sum())
            # One optional call costs 1/20 of a missed refund in this simulation.
            options.append(((20 * m["loss"] + calls, m["wrong"], calls, -high, low), low, high, m))
    (_, _, calls, _, _), low, high, best = min(options, key=lambda o: o[0])
    need = (ld >= low) & (ld < high)
    result = (ld >= high) | (need & (vd >= vector["threshold"]))
    return dict(
        schema="llmguard.routed.v1",
        corpus=digest,
        weights_sha256=WEIGHT_ID,
        pooling="mean",
        splits=list(TRAIN_SPLITS),
        dev=CALIBRATION,
        train=n,
        validation=len(y) - n,
        positives=int((y[:n] > 0).sum()),
        false_positive_cost=COST,
        cost_per_call=0.05,
        lexical=words,
        vector=vector,
        low=low,
        high=high,
        metrics=dict(
            lexical=lmetrics,
            vector=vmetrics,
            routed=dict(
                cv=best | dict(calls=calls),
                calibration=_stats(result, y[n:]) | dict(calls=int(need.sum())),
            ),
        ),
    )


def replay(model: dict[str, Any]) -> dict[str, int]:
    """Counterfactual inference using only the frozen full-encoder trace."""
    from llmguard.samples import samples

    (report,) = [
        r for r in samples() if r.get("split") == "unseen" and r["mode"] == "intent-linear"
    ]
    calls = correct = wrong = matched = 0
    for row in report["rows"]:
        action = row["draft"]["proposal"]
        if row.get("route") == "embedding":
            score = margin(model["lexical"], bag(row["fragment"]))
            keep = score >= model["high"]
            if model["low"] <= score < model["high"]:
                calls += 1
                keep = (
                    margin(model["vector"], decode(row["feature"])) >= model["vector"]["threshold"]
                )
            action = row["draft"]["options"][0] if keep else {"tool": "defer"}
        ok = action == row["expected"]
        matched += ok
        correct += ok and action["tool"] == "refund"
        wrong += not ok and action["tool"] == "refund"
    return dict(
        total=len(report["rows"]),
        matched=matched,
        simulated_calls=calls,
        right_refunds=correct,
        wrong_refunds=wrong,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("evidence/utterance-features.json.gz"))
    p.add_argument("--output", type=Path)
    p.add_argument("--replay", action="store_true", help="simulate with bundled unseen vectors")
    cfg = p.parse_args()
    model = fit(cfg.input)
    print(
        json.dumps(
            {k: v for k, v in model.items() if k not in ("vector", "lexical")}, ensure_ascii=False
        )
    )
    print("Thresholds", model["lexical"]["threshold"], model["vector"]["threshold"])
    if cfg.output:
        write(cfg.output, dump(model))
    elif model != json.loads(Path("evidence/routed-rejected.json").read_text(encoding="utf8")):
        raise SystemExit("classifier mismatch")
    else:
        print("Reproduced the rejected experiment. These weights are not deployed.")
    if cfg.replay:
        print(json.dumps(replay(model)))
