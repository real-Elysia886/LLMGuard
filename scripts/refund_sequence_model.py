"""Contextual readouts over the verified predicate only. Inference uses the standard library."""

from __future__ import annotations

import base64
import math
import operator
import struct

from scripts.refund_components_state import features
from scripts.refund_shift_eval import require
from scripts.refund_token_runtime import HALF, decode

SCHEMA = "llmguard.refund.sequence.v1"
CHANNELS = ("zh", "en")
MODES = ("forward", "bidirectional")
PROJECTION = 32
ROLE = 5
WIDTH = 20
INPUT_SCALE = 16.0
LOCAL_SCALE = 0.25
LOCAL = 167


def signals(tail, offsets, start, table):
    """A table lookup at the actual subword, never a hidden re-tokenization."""
    tail = tail.lower().replace("’", "'")
    lexical = tuple(x * LOCAL_SCALE for x in features(tail, table))
    roles = []
    for a, b in offsets:
        word = tail[max(0, a - start) : b - start].strip()
        value = table.get(word, 0)
        role = value % 10 if value else 4
        weight = min((value // 10) / 32, 2.0) if value else 1.0
        roles.append(tuple(weight if k == role else 0.0 for k in range(ROLE)))
    return lexical, roles


def unpack(value, m, n):
    blob = base64.b64decode(value, validate=True)
    require(len(blob) == 4 * m * n, "wrong layer size")
    rows = tuple(struct.iter_unpack(f"<{n}f", blob))
    require(all(math.isfinite(x) and abs(x) < 64 for row in rows for x in row), "invalid parameter")
    return rows


def params(mode):
    require(mode in MODES, "unknown architecture")
    count = 2 if mode == "bidirectional" else 1
    shapes = {"project.weight": (PROJECTION, 1024), "project.bias": (1, PROJECTION)}
    for suffix in ("", "_reverse")[:count]:
        for name, n in [("ih", PROJECTION + ROLE), ("hh", WIDTH)]:
            shapes["gru.weight_" + name + "_l0" + suffix] = (3 * WIDTH, n)
            shapes["gru.bias_" + name + "_l0" + suffix] = (1, 3 * WIDTH)
    shapes.update(
        {
            "state.weight": (1, 2 * count * WIDTH + LOCAL),
            "state.bias": (1, 1),
            "tag.weight": (1, count * WIDTH),
            "tag.bias": (1, 1),
        }
    )
    return shapes


def dot(x, y):
    # Identical summation order on all supported Python versions.
    require(len(x) == len(y), "bad activation width")
    return math.fsum(map(operator.mul, x, y))


def linear(mat, bias, x):
    return tuple(b + dot(row, x) for row, b in zip(mat, bias, strict=True))


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else 1 - 1 / (1 + math.exp(x))


def scan(tensors, sequence, suffix):
    a, b, c, d = (
        tensors["gru." + k + "_l0" + suffix]
        for k in ("weight_ih", "bias_ih", "weight_hh", "bias_hh")
    )
    h = (0.0,) * WIDTH
    out = []
    for x in sequence:
        u = linear(a, b[0], x)
        v = linear(c, d[0], h)
        gates = [sigmoid(q + r) for q, r in zip(u[: 2 * WIDTH], v[: 2 * WIDTH], strict=True)]
        new = [math.tanh(u[j + 2 * WIDTH] + gates[j] * v[j + 2 * WIDTH]) for j in range(WIDTH)]
        h = tuple(
            now + gates[j + WIDTH] * (past - now)
            for j, (past, now) in enumerate(zip(h, new, strict=True))
        )
        out.append(h)
    return out


def vote(score, peak, limits):
    if peak >= limits["maximum"]:
        return "extra_operation"
    if score < limits["cut"]:
        return "insufficient_fault"
    return None


class Network:
    """Small GRU. The reverse pass only sees positions in this one bounded complaint."""

    def __init__(self, mode, weights):
        self.mode = mode
        spec = params(mode)
        require(set(weights) == set(spec), "layer list")
        self.tensors = {k: unpack(weights[k], *size) for k, size in spec.items()}

    def scores(self, hidden, lexical, roles):
        w = self.tensors
        require(
            len(lexical) == LOCAL and 1 <= len(hidden) <= 127 and len(hidden) == len(roles),
            "bad input",
        )
        seq = []
        for h, role in zip(hidden, roles, strict=True):
            projection = linear(
                w["project.weight"], w["project.bias"][0], tuple(x * INPUT_SCALE for x in h)
            )
            seq.append(tuple(map(math.tanh, projection)) + tuple(role))
        states = scan(w, seq, "")
        if self.mode == "bidirectional":
            back = scan(w, reversed(seq), "_reverse")
            states = [a + b for a, b in zip(states, reversed(back), strict=True)]
        pooled = tuple(math.fsum(z) / len(z) for z in zip(*states, strict=True))
        pooled += tuple(max(z) for z in zip(*states, strict=True))
        score = linear(w["state.weight"], w["state.bias"][0], pooled + tuple(lexical))[0]
        tags = [linear(w["tag.weight"], w["tag.bias"][0], x)[0] for x in states]
        require(all(math.isfinite(x) for x in [score, *tags]), "invalid output")
        return round(score, 6), [round(z, 6) for z in tags]


class Context:
    def __init__(self, doc):
        require(
            doc["schema"] == SCHEMA
            and doc["selected"] == "bidirectional"
            and set(doc["models"]) == set(doc["cuts"]) == set(MODES),
            "unexpected policy",
        )
        self.models = {k: Network(k, doc["models"][k]) for k in MODES}
        self.cuts = doc["cuts"]
        self.selected = doc["selected"]
        for settings in self.cuts.values():
            require(set(settings) == set(CHANNELS), "missing language")
            for limit in settings.values():
                require(
                    type(limit["cut"]) is float
                    and math.isfinite(limit["cut"])
                    and limit["cut"] >= 0
                    and type(limit["maximum"]) is float
                    and math.isfinite(limit["maximum"])
                    and limit["maximum"] <= 0,
                    "invalid limits",
                )

    def evaluate(self, text, trace, note, table):
        scope = note["scope"]
        ev = note["evidence"]
        pred = note["prediction"]
        a, b = scope["start"], scope["end"]
        indices = ev["index"]
        require(
            not scope["hold"]
            and (a, b) == tuple(ev["span"])
            and 0 <= a < b <= len(text)
            and tuple(indices) == tuple(pred["positions"]),
            "unverified span",
        )
        offsets = [trace["offsets"][j] for j in indices]
        lexical, roles = signals(text[a:b], offsets, a, table)
        hidden = [decode(code, HALF) for code in ev["hidden"]]
        scores = {}
        for k, net in self.models.items():
            value, tags = net.scores(hidden, lexical, roles)
            limits = self.cuts[k][scope["lang"]]
            j = tags.index(max(tags))
            scores[k] = dict(
                score=value,
                tags=tags,
                peak=indices[j],
                peak_span=offsets[j],
                cut=limits["cut"],
                maximum=limits["maximum"],
                reason=vote(value, tags[j], limits),
            )
        return dict(model=self.selected, readouts=scores, reason=scores[self.selected]["reason"])
