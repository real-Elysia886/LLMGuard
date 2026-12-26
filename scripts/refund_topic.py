"""Small independent classifier for text *before* a complete refund request.

The classifier never sees the carrier clause. Its only positive effect is to
recommend a clarification. All fitting and calibration inputs come from train/dev.
"""

from __future__ import annotations

import argparse
import base64
import math
import re
from pathlib import Path

from llmguard.utterance import BUCKETS, bag, unpack
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA, clinc
from scripts.refund_student import ridge
from scripts.refund_transfer_data import INTENTS, SOURCE, save

MODEL = DATA / "refund-topic.json"
LABELS = (*INTENTS, "unrelated")
FORMAT = "llmguard.topic.int8.v1"


def clean(s):
    return " ".join(re.sub(r"\d+", "number", s.casefold()).split()).strip("!?。！？. ;；")


def pool():
    cases = read(SOURCE)["cases"]
    seen = set()
    parts = {}
    for key in ("train", "dev"):
        inputs = [
            (clean(x["instruction"]), INTENTS.index(x["intent"]))
            for x in cases
            if x["split"] == key
        ]
        inputs.extend((clean(x), len(INTENTS)) for x in clinc(key))
        rows = []
        for text, label in inputs:
            sig = signature(text)
            if not sig or sig in seen:
                continue
            seen.add(sig)
            rows.append((text, label))
        parts[key] = rows
    return parts


def probabilities(values, temperature):
    peak = max(values)
    scaled = [math.exp((z - peak) / temperature) for z in values]
    return [v / math.fsum(scaled) for v in scaled]


class Topic:
    def __init__(self, data):
        self.t = data["temperature"]
        self.minimum = data["threshold"]
        if (
            data["schema"] != FORMAT
            or data["labels"] != list(LABELS)
            or len(data["weights"]) != len(LABELS)
            or not 0.01 <= self.t <= 2
            or not 0.5 <= self.minimum <= 1
        ):
            raise ValueError("invalid topic model")
        self.params = [
            (unpack(item["int8"], BUCKETS), item["scale"], item["bias"]) for item in data["weights"]
        ]
        if not all(math.isfinite(b) and 0 < s < 100 for _, s, b in self.params):
            raise ValueError("invalid int8 parameters")

    def logits(self, text):
        x = bag(clean(text))
        return [
            round(math.fsum(w[j] * v for j, v in x.items()) * s + b, 8) for w, s, b in self.params
        ]

    def predict(self, text):
        return [round(v, 8) for v in probabilities(self.logits(text), self.t)]


def calibration(obj, rows):
    topic = Topic(obj)
    logits = [(topic.logits(text), label) for text, label in rows]

    def loss(temp):
        return round(
            -math.fsum(math.log(max(1e-15, probabilities(v, temp)[k])) for v, k in logits)
            / len(logits),
            8,
        )

    temp = min([x / 100 for x in range(2, 101)] + [1.5, 2], key=lambda t: (loss(t), -t))
    dev = [(round(probabilities(v, temp)[0], 8), y == 0) for v, y in logits]

    def count(cut):
        return dict(
            cut=cut,
            hit=sum(v >= cut and ok for v, ok in dev),
            false=sum(v >= cut and not ok for v, ok in dev),
        )

    grid = [count(x / 100) for x in (50, 60, 70, 80, 85, 90, 95, 97, 98, 99, 100)]
    winner = min(grid, key=lambda x: (x["false"], -x["hit"], -x["cut"]))
    return dict(
        temperature=temp,
        threshold=winner["cut"],
        calibration=dict(
            n=len(rows),
            positive=sum(k == 0 for v, k in logits),
            correct=sum(v.index(max(v)) == k for v, k in logits),
            nll1=loss(1),
            nll=loss(temp),
            grid=grid,
        ),
    )


def verify(path=MODEL):
    parts = pool()
    obj = read(path)
    expected = calibration(obj, parts["dev"])
    if (
        obj["source"] != digest(parts)
        or obj["rows"] != len(parts["train"])
        or digest({k: obj[k] for k in expected}) != digest(expected)
    ):
        raise ValueError("topic calibration")
    return Topic(obj)


def fit():
    limit_threads()
    import numpy as np

    parts = pool()
    rows = parts["train"]
    x = np.zeros((len(rows), BUCKETS))
    for i, (text, _) in enumerate(rows):
        for k, v in bag(text).items():
            x[i, k] = v
    y = np.eye(len(LABELS))[[k for _, k in rows]]
    w, b = ridge(x, y)
    params = []
    for col, bias in zip(w.T, b, strict=True):
        scale = float(np.max(np.abs(col))) / 127 or 1
        weights = np.rint(col / scale).astype(np.int8).tobytes()
        params.append(
            dict(
                int8=base64.b64encode(weights).decode("ascii"),
                scale=round(scale, 13),
                bias=round(float(bias), 12),
            )
        )
    obj = dict(
        schema=FORMAT,
        labels=list(LABELS),
        source=digest(parts),
        numpy=np.__version__,
        rows=len(rows),
        weights=params,
        temperature=1.0,
        threshold=1.0,
    )
    obj.update(calibration(obj, parts["dev"]))
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    checked = verify(a.path)
    print(checked.t, checked.minimum, read(a.path)["calibration"])
