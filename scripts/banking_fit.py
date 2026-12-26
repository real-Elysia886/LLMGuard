"""Fit CPU router heads. Select penalties on train-only validation, then fix cutoffs."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from llmguard.benchmark import METHODS, SETTINGS, rebuild, threshold
from llmguard.serde import dump, parse, write
from llmguard.triage import DIGESTS, ENCODERS, N_CLASSES, TRAIN, Router
from scripts.banking_data import features, load


def partition(
    labels: np.ndarray, shots: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Five dev plus five calibration rows per class. No test access."""
    rng = random.Random(seed)
    fit, dev, cal = [], [], []
    for label in range(N_CLASSES):
        group = np.flatnonzero(labels[:TRAIN] == label).tolist()
        rng.shuffle(group)
        dev.extend(group[:5])
        cal.extend(group[5:10])
        fit.extend(group[10 : 10 + shots] if shots else group[10:])
    return np.array(fit), np.array(dev), np.array(cal)


def _terms(s: str) -> Counter[str]:
    words = re.findall("[a-z0-9]+", s.lower())
    return Counter(words + [x + " " + y for x, y in zip(words, words[1:], strict=False)])


def lexical(texts: list[str], labels: np.ndarray, fit: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """Unigram/bigram TF-IDF with unit-length class centroids."""
    df: Counter[str] = Counter()
    for i in fit:
        df.update(_terms(texts[i]).keys())
    weights = {k: math.log((len(fit) + 1) / (v + 1)) + 1 for k, v in df.items()}

    def transform(s: str) -> dict[str, float]:
        p = {k: (1 + math.log(n)) * weights[k] for k, n in _terms(s).items() if k in weights}
        norm = math.sqrt(sum(v * v for v in p.values())) or 1.0
        return {k: v / norm for k, v in p.items()}

    centers = [Counter() for _ in range(N_CLASSES)]
    for i in fit:
        centers[labels[i]].update(transform(texts[i]))
    inverted = defaultdict(list)
    for label, c in enumerate(centers):
        length = math.sqrt(sum(v * v for v in c.values()))
        for key, v in c.items():
            inverted[key].append((label, v / length))
    scores = np.zeros((len(ix), N_CLASSES))
    for j, i in enumerate(ix):
        for term, weight in transform(texts[i]).items():
            for label, v in inverted[term]:
                scores[j, label] += weight * v
    return scores


def _rank(scores: np.ndarray) -> list[list[int]]:
    top = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    pair = np.take_along_axis(scores, top[:, :2], axis=1)
    gap = np.rint(1e6 * (pair[:, 0] - pair[:, 1])).astype(np.int64)
    return np.column_stack((top, gap)).tolist()


def _head(
    x: np.ndarray, y: np.ndarray, fit: np.ndarray, dev: np.ndarray
) -> tuple[np.ndarray, dict[str, Any], list[int]]:
    center = x[fit].mean(axis=0).round(10)
    xc = x - center
    xc /= np.linalg.norm(xc, axis=1, keepdims=True)
    a = xc[fit]
    b = np.eye(N_CLASSES)[y[fit]]
    gram = a.T @ a
    rhs = a.T @ b
    choices = []
    results = []
    for penalty in (0.05, 0.2, 1.0, 5.0):
        w = np.linalg.solve(gram + np.eye(len(center)) * penalty, rhs)
        scale = (np.max(np.abs(w), axis=0) / 127).round(10)
        quant = np.rint(w / scale).clip(-127, 127).astype(np.int8)
        projected = quant * scale
        results.append(int((np.argmax(xc[dev] @ projected, axis=1) == y[dev]).sum()))
        params = {
            "weights": base64.b64encode(quant.T.tobytes()).decode("ascii"),
            "scales": scale.tolist(),
            "center": center.tolist(),
        }
        choices.append((projected, params))
    best, params = choices[results.index(max(results))]
    return xc @ best, params, results


def fit_all(data: Path, dirs: list[Path], output: Path) -> None:
    texts, y, names = load(data)
    output.mkdir(parents=True, exist_ok=False)
    models = {}
    runtime = {}
    for folder in dirs:
        params = parse((folder / "params.json").read_text(encoding="utf8"))
        key = params["weights"]
        x, ms, tokens = features(folder)
        models[key] = x
        runtime[key] = {
            "server_sha256": params["llama_server"],
            "threads": params["threads"],
            "us": np.rint(ms[TRAIN:] * 1000).astype(np.int64).tolist(),
            "tokens": tokens[TRAIN:].tolist(),
        }
    if set(models) != set(ENCODERS):
        raise ValueError("provide one cache for each encoder")
    traces = []
    heads = {}
    for shots, seed in SETTINGS:
        train, dev, cal = partition(y, shots, seed)
        for method in METHODS:
            trace: dict[str, Any] = {}
            if method == "tfidf":
                all_scores = lexical(
                    texts, y, train, np.concatenate([cal, np.arange(TRAIN, len(texts))])
                )
                scores = all_scores[len(cal) :]
                calib = all_scores[: len(cal)]
            else:
                all_scores, head, trace["validation"] = _head(models[method], y, train, dev)
                scores = all_scores[TRAIN:]
                calib = all_scores[cal]
            trace["calibration"] = [r[-1] for r in _rank(calib)]
            trace["ranked"] = _rank(scores)
            if shots == 0 and method != "tfidf":
                params = {
                    **head,
                    "schema": "llmguard.router.v1",
                    "encoder": method,
                    "names": names,
                    "dataset": DIGESTS,
                    "threshold": threshold(trace["calibration"], 75),
                }
                router = Router.from_params(params)
                # Compare all online int8 dot products and margins with the vectorized trainer.
                live = np.array(
                    [router.scores(tuple(map(float, v))) for v in models[method][TRAIN:]]
                )
                if _rank(live) != trace["ranked"]:
                    raise ValueError("online dot products disagree with training output")
                filename = ENCODERS[method].model + "-router.json"
                write(output / filename, dump(params))
                heads[method] = hashlib.sha256((output / filename).read_bytes()).hexdigest()
            traces.append(trace)
            print(shots, seed, method[:8], "complete", flush=True)
    report = rebuild(
        {"test_labels": y[TRAIN:].tolist(), "names": names, "runs": traces, "timing": runtime}
    )
    write(output / "routing.json", dump(report))
    raw = gzip.compress(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0
    )
    with (output / "routing.json.gz").open("xb") as file:
        file.write(raw)
    write(
        output / "routing-index.json",
        dump({"sha256": hashlib.sha256(raw).hexdigest(), "heads": heads}),
    )
    for run in report["runs"]:
        stats = run["metrics"]
        print(
            run["shots"],
            run["seed"],
            run["method"][:8],
            stats["top1"],
            stats["top3"],
            stats["profiles"][2],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--features", type=Path, nargs=2, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    fit_all(args.data, args.features, args.output)
