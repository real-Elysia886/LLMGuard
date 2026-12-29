"""One masked text -> one of four questions or abstention. No access to a ledger."""

from __future__ import annotations

import math
from typing import Any

from llmguard.clarification import ClarificationDecision, encode
from llmguard.live import anchor
from llmguard.utterance import bag
from scripts.refund_clarify_data import LABELS, Case
from scripts.refund_student import ridge

ARMS = ("strict", "ask_all", "student", "words", "base", "adapted", "general")
LEARNED = ("words", "base", "adapted")
MODELS = ("base", "adapted", "general")
OPTIONS = ("stop", *LABELS)
SYSTEM = """Classify one synthetic customer message in Chinese or English for a refund desk.
[id] means a known order, [sum] a money amount. Select only one integer.
0 = no present customer request (policy, demo, guide, title, narrative or uncertain).
1 = they request a refund with an order but need to specify the amount.
2 = they request a refund but the order is missing.
3 = they want a balance or refund status lookup and the order is missing.
4 = they want to discuss a refund with both order and amount, need confirmation of intent.
Judge the speaker's actual request. Do not answer the customer. Return just the digit."""
FORMAT = {"type": "integer", "enum": list(range(len(OPTIONS)))}


def lexical(text: str) -> list[float]:
    from llmguard.utterance import BUCKETS

    values = [0.0] * BUCKETS
    for i, value in bag(text).items():
        values[i] = value
    return values


def fit(rows: list[Case], features: list[list[float]]) -> dict[str, Any]:
    import numpy as np

    if len(rows) != len(features) or any(not c.key.startswith("train-") for c in rows):
        raise ValueError("fit split")
    binary = [1 if c.expected in LABELS else -1 for c in rows]
    y = [[int(c.expected == label) for label in LABELS] for c in rows]
    x = np.asarray(features, dtype=np.float64)
    keep = np.array(binary) > 0
    w, b = ridge(x, np.asarray(binary, dtype=np.float64))
    fields, intercept = ridge(x[keep], np.asarray(y, dtype=np.float64)[keep])
    return dict(ask=w.tolist(), bias=float(b), fields=fields.T.tolist(), offsets=intercept.tolist())


def predict(head: dict[str, Any], features: list[float]) -> list[float]:
    def dot(x: list[float], bias: float) -> float:
        return round(math.fsum(i * j for i, j in zip(x, features, strict=True)) + bias, 8)

    vals = [dot(head["ask"], head["bias"])]
    for w, b in zip(head["fields"], head["offsets"], strict=True):
        vals.append(dot(w, b))
    if len(vals) != 5 or not all(math.isfinite(v) for v in vals):
        raise ValueError("invalid classification")
    return vals


def select(scores: list[float], threshold: float | None) -> int:
    if threshold is None or scores[0] < threshold:
        return 0
    return max(range(1, len(scores)), key=lambda i: scores[i])


def decide(text: str, choice: int, margin: float | None = None) -> str:
    if type(choice) is not int or not 0 <= choice < len(OPTIONS):
        raise ValueError("invalid class")
    if choice == 0:
        return encode(ClarificationDecision(None))
    # Bounded monotone diagnostic. For a hard decision report 1, never a probability.
    score = 1.0 if margin is None else 0.5 + math.atan(margin) / math.pi
    return encode(ClarificationDecision(OPTIONS[choice], anchor(text), score))


def policy(text: str) -> int:
    from llmguard.scope import inspect_request

    # The very same host rule, on the visible placeholders. No label access.
    scope = inspect_request(text.replace("[id]", "AB12").replace("[sum]", "10 yuan"))
    return OPTIONS.index(scope.question or "stop")
