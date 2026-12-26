"""Train or run an 8 KiB int8 student. Prediction needs only the base package."""

from __future__ import annotations

import base64

from llmguard.utterance import BUCKETS, bag, margin


def score(head: dict, text: str) -> float:
    return margin(head, bag(text))


def ridge(x, targets):
    import numpy as np

    center = x.mean(axis=0)
    x = x - center
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += 0.1
    w = x.T @ np.linalg.solve(gram, targets - targets.mean(axis=0))
    return w, targets.mean(axis=0) - center @ w


def students(texts, labels, teacher):
    import numpy as np

    # Identical solver, features and training examples. Change only the targets.
    y = np.asarray(labels, dtype=np.float32)
    soft = np.tanh(np.asarray(teacher, dtype=np.float32))
    if (
        y.shape != soft.shape
        or y.shape != (len(texts),)
        or not np.isfinite(soft).all()
        or set(y) != {-1, 1}
    ):
        raise ValueError("invalid training targets")
    x = np.zeros((len(texts), BUCKETS), dtype=np.float32)
    for i, text in enumerate(texts):
        for k, value in bag(text).items():
            x[i, k] = value
    w, bias = ridge(x, np.stack([y, (y + soft) / 2], axis=1))
    result = {}
    for j, tag in enumerate(("hard", "distilled")):
        scale = float(np.max(abs(w[:, j]))) / 127 or 1.0
        weights = np.rint(w[:, j] / scale).astype(np.int8).tobytes()
        result[tag] = dict(
            weights=base64.b64encode(weights).decode(), scale=scale, bias=float(bias[j])
        )
    return result
