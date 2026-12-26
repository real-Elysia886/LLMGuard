"""Rebuild two quantized classifiers from saved Qwen embeddings (NumPy only)."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from llmguard.probe import WEIGHT_ID, decode
from llmguard.serde import dump, write
from llmguard.utterance import BUCKETS, CALIBRATION, TRAIN_SPLITS, bag, margin
from scripts.utterance_features import corpus, fingerprint

PENALTIES = (0.025, 0.1, 0.4, 1.0, 4.0)
# Development utility. Wrongly proposing a write costs five missed requests.
# This is a modelling choice, unrelated to either real money or execution policy.
COST = 5


def solve(x: np.ndarray, y: np.ndarray):
    center = x.mean(axis=0)
    centered = x - center
    gram = centered @ centered.T
    for lam in PENALTIES:
        w = centered.T @ np.linalg.solve(gram + np.eye(len(y)) * lam, y - y.mean())
        scale = np.abs(w).max() / 127
        yield dict(
            penalty=lam,
            weights=base64.b64encode(np.rint(w / scale).astype(np.int8)).decode(),
            scale=round(float(scale), 10),
            bias=round(float(y.mean() - center @ w), 10),
        )


def _cost(scores: np.ndarray, gold: np.ndarray, t: float) -> tuple[int, int, int]:
    wrong = int(((scores >= t) & (gold < 0)).sum())
    miss = int(((scores < t) & (gold > 0)).sum())
    return COST * wrong + miss, wrong, miss


def fit(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rb") as src:
        batch = json.loads(src.read(4_000_001))
    texts, labels, n = corpus()
    if (
        batch["schema"] != "llmguard.sentences.v1"
        or batch["weights_sha256"] != WEIGHT_ID
        or batch["pooling"] != "mean"
        or batch["corpus"] != fingerprint(texts, labels, n)
        or len(batch["vectors"]) != len(texts)
    ):
        raise ValueError("mismatched features")
    vectors = [decode(v) for v in batch["vectors"]]
    sparse = [bag(t) for t in texts]
    words = np.zeros((n, BUCKETS))
    for i, row in enumerate(sparse[:n]):
        for k, v in row.items():
            words[i, k] = v
    y = np.asarray(labels[:n])
    dev = np.asarray(labels[n:])
    results = []
    for tag, x, queries in [
        ("vector", np.asarray(vectors[:n]), vectors[n:]),
        ("words", words, sparse[n:]),
    ]:
        choices = []
        for p in solve(x, y):
            scores = np.asarray([margin(p, s) for s in queries])
            for j in range(1, 16):
                t = j * 0.05
                loss, wrong, miss = _cost(scores, dev, t)
                gap = float(np.min(np.abs(scores - t)))
                choices.append(((loss, wrong, -gap, -p["penalty"]), p, round(t, 2), scores))
        (loss, wrong, *_), winner, threshold, scores = min(choices, key=lambda a: a[0])
        results.append(
            (
                winner,
                threshold,
                scores,
                dict(
                    type=tag,
                    loss=loss,
                    wrong=wrong,
                    missed=loss - COST * wrong,
                    threshold=threshold,
                ),
            )
        )
    (vector, threshold, vs, vstats), (lexical, min_band, ls, lstats) = results
    # Search the smallest ambiguous band that minimizes validation cost. Never
    # relax the lexical cutoff for the purpose of avoiding a model call.
    bands = []
    for b in (i / 20 for i in range(1, 41) if i / 20 >= min_band):
        need = np.abs(ls) < b
        decision = np.where(need, vs >= threshold, ls >= b)
        loss, wrong, miss = _cost(decision, dev, 0.5)
        bands.append(((loss, wrong, int(need.sum()), b), miss))
    (loss, wrong, calls, band), miss = min(bands)
    return dict(
        schema="llmguard.utterance.v1",
        corpus=batch["corpus"],
        weights_sha256=WEIGHT_ID,
        pooling="mean",
        splits=list(TRAIN_SPLITS),
        dev=CALIBRATION,
        train=n,
        validation=len(dev),
        false_positive_cost=COST,
        words=lexical,
        vector=vector,
        band=band,
        write_threshold=threshold,
        calibration=[
            vstats,
            lstats,
            dict(type="hybrid", loss=loss, wrong=wrong, missed=miss, calls=calls, band=band),
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("evidence/utterance-features.json.gz"))
    p.add_argument("--output", type=Path)
    cfg = p.parse_args()
    model = fit(cfg.input)
    print(json.dumps(model["calibration"], ensure_ascii=False))
    if cfg.output:
        write(cfg.output, dump(model))
    elif model != json.loads(Path("llmguard/assets/utterance.json").read_text(encoding="utf8")):
        raise SystemExit("classifier mismatch")
    else:
        print("Both fitted classifiers match the release weights.")
