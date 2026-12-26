"""Small, deterministic ridge regression. Fit on train, choose hyperparameters on dev."""

from __future__ import annotations

import gzip
import hashlib
import math
from importlib.resources import files
from operator import mul
from typing import Any

from llmguard.probe import WEIGHT_ID, decode, lexical_score, ngrams, quantize, vector_score
from llmguard.serde import dump, parse


def corpus() -> dict[str, list[list[str]]]:
    asset = files("llmguard").joinpath("assets").joinpath("contexts.json")
    pairs = dict(parse(asset.read_text(encoding="utf8")))
    texts = [
        s.strip().casefold() for name in ("train", "dev") for pair in pairs[name] for s in pair
    ]
    if len(set(texts)) != len(texts) or any(
        len(p) != 2 for section in pairs.values() for p in section
    ):
        raise ValueError("expected distinct positive/negative pairs")
    return pairs


def training_vectors() -> dict[str, Any]:
    asset = files("llmguard").joinpath("assets").joinpath("features.json.gz")
    with asset.open("rb") as f, gzip.GzipFile(fileobj=f) as compressed:
        raw = compressed.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("training archive too large")
    return dict(parse(raw.decode("utf8")))


def _solve(gram: list[list[float]], penalty: float) -> list[float]:
    """Solve (XX^T + lambda I) a = y with Cholesky, y alternating +1, -1."""
    n = len(gram)
    lower = [[0.0] * n for _ in range(n)]
    out = [0.0] * n
    for i, row in enumerate(lower):
        for j in range(i):
            row[j] = (gram[i][j] - sum(map(mul, row[:j], lower[j]))) / lower[j][j]
        row[i] = math.sqrt(gram[i][i] + penalty - sum(x * x for x in row[:i]))
        label = 1 if i % 2 == 0 else -1
        out[i] = (label - sum(map(mul, row[:i], out))) / row[i]
    for i in reversed(range(n)):
        out[i] = (out[i] - sum(lower[j][i] * out[j] for j in range(i + 1, n))) / lower[i][i]
    return out


def _matrix(
    rows: list[tuple[float, ...]],
) -> tuple[list[list[float]], list[list[float]], list[float]]:
    center = [sum(col) / len(rows) for col in zip(*rows, strict=True)]
    centered = [[v - m for v, m in zip(row, center, strict=True)] for row in rows]
    gram = [[sum(map(mul, x, y)) for y in centered[: i + 1]] for i, x in enumerate(centered)]
    return gram, centered, center


def _tune(
    name: str, texts: list[str], n: int, vectors: list[str] | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    # The lexical baseline never sees dev-only vocabulary during fitting.
    if vectors is None:
        features = [ngrams(s) for s in texts[:n]]
        vocabulary = sorted({key for row in features for key in row})
        train = [tuple(row.get(k, 0.0) for k in vocabulary) for row in features]
    else:
        train = [decode(vec) for vec in vectors[:n]]
    gram, centered, center = _matrix(train)
    trials = []
    for penalty in (0.025, 0.1, 0.4, 1.0):
        a = _solve(gram, penalty)
        w = [sum(map(mul, col, a)) for col in zip(*centered, strict=True)]
        params: dict[str, Any] = {"bias": round(-sum(map(mul, w, center)), 10)}
        if vectors is None:
            params["terms"] = {k: round(v, 10) for k, v in zip(vocabulary, w, strict=True)}
            scores = [lexical_score(s, params) for s in texts[n:]]
        else:
            params["weights"], params["scale"] = quantize(w)
            scores = [vector_score(decode(v), params) for v in vectors[n:]]
        for threshold in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
            missed = sum(s < threshold for s in scores[::2])
            wrong = sum(s >= threshold for s in scores[1::2])
            # Prefer fewer false positives, then larger separation and a simpler fit.
            loss = 2 * wrong + missed
            gap = round(min(abs(s - threshold) for s in scores), 6)
            summary = dict(
                method=name,
                penalty=penalty,
                threshold=threshold,
                missed=missed,
                wrong=wrong,
                loss=loss,
                margin=gap,
            )
            trials.append(((loss, wrong, -gap, -penalty), summary, params))
    _, best, model = min(trials, key=lambda row: row[0])
    return best, model | {"threshold": best["threshold"]}


def fit(records: dict[str, Any]) -> dict[str, Any]:
    pairs = corpus()
    texts = [s for part in ("train", "dev") for pair in pairs[part] for s in pair]
    n = 2 * len(pairs["train"])
    sha = hashlib.sha256(dump(pairs).encode()).hexdigest()
    if (
        records["schema"] != "llmguard.features.v1"
        or records["texts"] != texts
        or records["weights_sha256"] != WEIGHT_ID
        or records["corpus_sha256"] != sha
        or any(len(records[k]) != len(texts) for k in ("mean", "last"))
    ):
        raise ValueError("training input mismatch")
    lexical, words = _tune("chars", texts, n, None)
    # Use the smallest band on a fixed grid that covers all validation errors.
    residuals = [lexical_score(s, words) - words["threshold"] for s in texts[n:]]
    band = next(
        (
            b / 20
            for b in range(1, 21)
            if all(abs(v) < b / 20 or (v < 0) == bool(i % 2) for i, v in enumerate(residuals))
        ),
        2.0,
    )
    options = [_tune(k, texts, n, records[k]) for k in ("mean", "last")]
    best, model = min(options, key=lambda x: (x[0]["loss"], x[0]["wrong"], -x[0]["margin"]))
    return {
        "schema": "llmguard.probe.v1",
        "weights_sha256": WEIGHT_ID,
        "corpus_sha256": sha,
        "train": n,
        "dev": len(texts) - n,
        "band": band,
        "validation": [lexical, *(summary for summary, _ in options)],
        "pooling": best["method"],
        "linear": model,
        "lexical": words,
    }
