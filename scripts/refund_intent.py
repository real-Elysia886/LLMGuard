"""A read-only four-intent student. Text scores cannot override host state or Q8."""

from __future__ import annotations

import argparse
import base64
import math
import re
from pathlib import Path

from llmguard.utterance import BUCKETS, bag, mask, normalize, unpack
from scripts.refund_agent import AgentContext, validate_decision
from scripts.refund_context import DIM, features
from scripts.refund_eval import read, write
from scripts.refund_gguf import limit_threads
from scripts.refund_intent_data import INTENTS, digest, expansion, label
from scripts.refund_student import ridge

MODEL = Path("evidence/refund-intent-model.json")
ARMS = ("full", "ending")
DIMS = {"full": BUCKETS, "ending": DIM}
FEATURES = {"full": bag, "ending": features}
CLAUSE = re.compile(r"[^。？！!?;；.\n]+[。？！!?;；.\n]*")
SCHEMA = "llmguard.intent-review.v1"


def probabilities(logits, temp):
    if len(logits) != 4 or not all(math.isfinite(x) for x in logits) or not 0.01 <= temp <= 10:
        raise ValueError("invalid score or temperature")
    peak = max(logits)
    raw = [math.exp((x - peak) / temp) for x in logits]
    return [x / math.fsum(raw) for x in raw]


def nll(examples, temp):
    return -math.fsum(math.log(max(probabilities(v, temp)[k], 1e-15)) for v, k in examples) / len(
        examples
    )


def calibrate(model):
    # The grid and tie break are independent of the new test labels.
    dev = [(model.logits(r.text), INTENTS.index(label(r))) for r in expansion("dev")]
    grid = [k / 100 for k in range(3, 101)] + [1.5, 2.0, 3.0]
    best = min(grid, key=lambda t: (nll(dev, t), -t))
    return {"temperature": best, "before": round(nll(dev, 1), 8), "after": round(nll(dev, best), 8)}


def fit(train=None, names=ARMS):
    limit_threads()
    import numpy as np

    train = expansion("train") if train is None else train
    y = np.eye(len(INTENTS), dtype=np.float64)[[INTENTS.index(label(r)) for r in train]]
    result = {}
    for name in names:
        x = np.zeros((len(train), DIMS[name]), dtype=np.float64)
        for i, r in enumerate(train):
            for k, v in FEATURES[name](r.text).items():
                x[i, k] = v
        w, b = ridge(x, y)
        del x
        heads = []
        for col, bias in zip(w.T, b, strict=True):
            scale = float(np.max(np.abs(col))) / 127 or 1
            q = np.rint(col / scale).astype(np.int8).tobytes()
            heads.append(
                dict(
                    weights=base64.b64encode(q).decode(),
                    scale=round(scale, 13),
                    bias=round(float(bias), 12),
                )
            )
        obj = dict(name=name, heads=heads)
        obj["calibration"] = calibrate(Student(obj))
        result[name] = obj
    return dict(
        schema=SCHEMA,
        train=digest([(r.text, label(r)) for r in train]),
        classes=list(INTENTS),
        models=result,
        numpy=np.__version__,
    )


class Student:
    def __init__(self, obj):
        self.name = obj["name"]
        self.heads = [
            (unpack(h["weights"], DIMS[self.name]), h["scale"], h["bias"]) for h in obj["heads"]
        ]
        if len(self.heads) != 4 or not all(
            math.isfinite(s) and s > 0 and math.isfinite(b) for _, s, b in self.heads
        ):
            raise ValueError("invalid int8 head")
        self.temperature = obj.get("calibration", {}).get("temperature", 1.0)

    def logits(self, text):
        x = FEATURES[self.name](text)
        return [
            round(math.fsum(w[i] * v for i, v in x.items()) * s + b, 9) for w, s, b in self.heads
        ]

    def classify(self, text):
        if (
            len(text) > 360
            or text.count("[id]") != 1
            or text.count("[sum]") != 1
            or re.search(r"\d", text)
        ):
            raise ValueError("expected bounded masked text")
        logits = self.logits(text)
        p = probabilities(logits, self.temperature)
        top = max(range(len(p)), key=p.__getitem__)
        return dict(
            intent=INTENTS[top],
            confidence=round(p[top], 8),
            priority=round(p[0] + p[1], 8),
            scores=[round(x, 8) for x in p],
            logits=logits,
        )

    def evidence(self, text, prediction):
        # Deletion measures score sensitivity. It does not establish causation or consent.
        k = INTENTS.index(prediction["intent"])
        parts = [m.span() for m in CLAUSE.finditer(text) if m.group().strip()]
        if not parts:
            raise ValueError("empty evidence")
        if len(parts) > 8:
            parts = [(0, len(text))]

        def change(span):
            start, end = span
            x = (text[:start] + " " + text[end:]).strip()
            return round(prediction["logits"][k] - self.logits(x)[k], 9)

        start, end = max(parts, key=change)
        return dict(start=start, end=end, quote=text[start:end], margin_drop=change((start, end)))


def contract(model, message, context, decision, screen, *, stale=False):
    """The caller supplies a host-validated observation. No ticket fields reach the model."""
    if type(stale) is not bool or not isinstance(context, AgentContext):
        raise ValueError("invalid host snapshot")
    validate_decision(decision, screen)
    if context.phase != decision["phase"] or context.follow_up != decision["follow_up"]:
        raise ValueError("different intake state")
    path = decision["path"]
    result = dict(
        schema=SCHEMA,
        phase=context.phase,
        follow_up=context.follow_up,
        stale=stale,
        source=path,
        reason=decision["reason"],
        action="defer_to_host",
        review_pool=False,
        requires_review=False,
        classification=None,
        evidence=None,
    )
    if stale:
        return dict(result, action="discard", reason="stale")
    if context.reason or path == "state":
        return result
    result["requires_review"] = decision["requires_review"]
    if path not in ("student", "q8", "manual", "needs_review"):
        return result
    text = mask(normalize(message))
    if len(text) > 360:
        return dict(result, reason="text_limit")
    c = model.classify(text)
    result.update(classification=c, evidence=model.evidence(text, c))
    if decision["keep"]:
        result["action"] = "require_approval"
    elif path in ("student", "q8"):
        result.update(action="rank_for_review", review_pool=True, requires_review=True)
    else:
        result["action"] = "existing_review"
    return result


def load(path=MODEL):
    obj = read(path)
    if (
        obj["schema"] != SCHEMA
        or obj["classes"] != list(INTENTS)
        or obj["train"] != digest([(r.text, label(r)) for r in expansion("train")])
    ):
        raise ValueError("unexpected training pool or class order")
    return {a: Student(obj["models"][a]) for a in ARMS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("choose a fresh model path")
    trained = fit()
    write(args.output, trained)
    print(
        args.output,
        args.output.stat().st_size,
        {a: v["calibration"] for a, v in trained["models"].items()},
    )
