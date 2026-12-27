"""Train and calibrate a request-only readout with a paired least-squares objective."""

from __future__ import annotations

import argparse
import base64
import math
from collections import Counter, defaultdict
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_contrast_features import LEX, SIZE, covered, signals
from scripts.refund_contrast_length import MORE, examples
from scripts.refund_contrast_source import FOLDER, VECTORS, vectors
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_grounding_fit import MODEL as FORMER
from scripts.refund_grounding_fit import combined, decode, load_heads
from scripts.refund_grounding_rules import inspect_scope
from scripts.refund_intent_data import digest
from scripts.refund_resolver_fit import script
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_transfer_data import save

FIRST = FOLDER / "head.json"
MODEL = FOLDER / "balanced.json"
MODES = ("paired", "joint", "lexical", "vector")
SLICES = ("zh", "en", "mixed")
SCHEMA = "llmguard.contrast.v1"


def population(*, balanced=True):
    parts = combined()
    extra = vectors()
    if balanced:
        for k, part in vectors(MORE, examples).items():
            extra[k].extend(part)
    used = set()
    for k, rows in parts.items():
        rows.extend(extra[k])
        for r, _, _ in rows:
            sig = normalize(before(r.text))
            require(sig and sig not in used, "lead reused " + r.key)
            used.add(sig)
    return parts


class Probe:
    def __init__(self, mode, obj):
        self.mode = mode
        self.v = decode(obj["v"], PACK)
        self.p = decode(obj["p"], LEX)
        self.b = obj["b"]
        self.cut = obj["cut"]
        require(
            mode in MODES
            and set(self.cut) == {"covered", "free"}
            and all(
                type(x) is float and math.isfinite(x)
                for x in (*self.p, *self.v, self.b, *self.cut.values())
            )
            and min(self.cut.values()) >= 0.0
            and (mode != "vector" or not any(self.p))
            and (mode != "lexical" or not any(self.v)),
            "invalid probe",
        )

    def score(self, x, v, channel):
        require(
            type(v) in (list, tuple)
            and len(v) == 1024
            and all(type(a) in (float, int) and math.isfinite(a) for a in v)
            and abs(math.hypot(*v) - 1) < 1e-4,
            "invalid vector",
        )
        word = math.fsum(a * self.p[i] for i, a in x.items())
        vec = math.fsum(a * b for a, b in zip(v, self.v, strict=True))
        total = round(self.b + word + vec, 7)
        cut = self.cut[channel]
        require(math.isfinite(total), "non-finite score")
        return dict(
            score=total,
            cut=cut,
            passed=total >= cut,
            language=round(word, 7),
            semantic=round(vec, 7),
        )


def channel_for(lead, item):
    return "covered" if covered(lead, item) else "free"


def supported(heads, channel):
    # This is a necessary but insufficient condition. A simple catalog-bound
    # utterance can be resolved by the joint classifier despite a low pure vector
    # score. Free text must pass both, even on a previously accepted question.
    return heads["joint"]["margin"] >= 0.0 and (
        channel == "covered" or heads["vector"]["margin"] >= 0.12
    )


def development(dev):
    old = load_heads(read(FORMER))
    for r, item, v in dev:
        lead = before(r.text)
        x = signals(lead, item)
        route = channel_for(lead, item)
        h = {m: old[m].score(lead, item, v) for m in ("joint", "vector")}
        stage = not inspect_scope(r.message, item)["hold"]
        yield r, script(lead), x, v, route, stage, supported(h, route)


def calibrate(mode, obj, dev):
    probe = Probe(mode, obj)
    total = []
    for r, lang, x, v, channel, scope, yes in dev:
        val = probe.score(x, v, channel)["score"]
        total.append((r, lang, channel, scope, yes, val))
    # A development negative can only raise the floor. Separate the free and
    # order-bound strata. Keep the highest negative even when all scores are low.
    limits = {}
    cuts = {}
    for channel in ("covered", "free"):
        negatives = [
            z for r, s, c, scope, yes, z in total if not r.gold and c == channel and scope and yes
        ]
        limits[channel] = max(negatives, default=None)
        cuts[channel] = max(0.0, round(max(negatives, default=-1) + 0.03, 7))

    def stats(rows):
        rows = list(rows)
        return dict(
            pos=sum(r.gold for r, z in rows),
            neg=sum(not r.gold for r, z in rows),
            keep=sum(r.gold and z for r, z in rows),
            wrong=sum(not r.gold and z for r, z in rows),
        )

    def block(row):
        r, s, c, scope, yes, z = row
        return r, scope and yes and z >= cuts[c]

    return dict(
        cut=cuts,
        limits=limits,
        raw=stats((r, z >= cuts[c]) for r, _, c, _, _, z in total),
        screened=stats(map(block, total)),
        by_kind={
            g: stats(block(t) for t in total if t[0].kind == g)
            for g in sorted({t[0].kind for t in total})
        },
        by_language={s: stats(block(t) for t in total if t[1] == s) for s in SLICES},
        channels={c: stats(block(t) for t in total if t[2] == c) for c in cuts},
        disagreement_only=stats((r, scope and yes) for r, s, c, scope, yes, z in total),
    )


def pick(board):
    def loss(m):
        x = board[m]
        return (
            x["screened"]["wrong"],
            -min(t["keep"] / t["pos"] for t in x["by_language"].values()),
            -x["screened"]["keep"],
            x["raw"]["wrong"],
        )

    return min(MODES, key=loss)


def training_info(data, balanced):
    return dict(
        **(dict(long=sha(MORE)) if balanced else {}),
        vectors=sha(VECTORS),
        grounding=sha(FORMER),
        population={
            k: dict(n=len(entries), classes=dict(Counter(r.kind for r, _, _ in entries)))
            for k, entries in data.items()
        },
    )


def fit(*, balanced=True):
    limit_threads()
    import numpy as np

    data = population(balanced=balanced)
    dev = list(development(data["dev"]))
    rows = data["train"]
    mat = np.zeros((len(rows), SIZE + 1024), dtype=np.float64)
    y = np.zeros(len(rows), dtype=np.float64)
    matched = defaultdict(list)
    for i, (r, t, v) in enumerate(rows):
        for j, z in signals(before(r.text), t).items():
            mat[i, j] = z
        mat[i, SIZE:] = v
        y[i] = 1 if r.gold else -1
        if r.order.startswith("V"):
            matched[r.group].append(i)
    require(
        len(matched) == (384 if balanced else 240)
        and all(len(g) == 5 and y[g].sum() == -3 for g in matched.values()),
        "bad contrasts",
    )
    board = {}
    heads = {}
    for mode in MODES:
        check_memory()
        x = mat.copy()
        target = y.copy()
        if mode == "paired":
            # For the five versions per underlying sentence, double centered
            # features AND centered targets, equivalent to an additional penalty
            # of 3 times the within-set residual sum of squares.
            for g in matched.values():
                x[g] += mat[g] - mat[g].mean(0)
                target[g] += y[g] - y[g].mean()
        if mode == "vector":
            x[:, :SIZE] = 0
        if mode == "lexical":
            x[:, SIZE:] = 0
        center = x.mean(0)
        x -= center
        gram = x @ x.T
        gram.flat[:: len(rows) + 1] += 0.25
        weights = x.T @ np.linalg.solve(gram, target - target.mean())
        bias = target.mean() - center @ weights
        del gram, x
        obj = dict(
            v=base64.b64encode(PACK.pack(*weights[SIZE:])).decode(),
            p=base64.b64encode(LEX.pack(*weights[:SIZE])).decode(),
            b=round(float(bias), 11),
            cut=dict(covered=0.0, free=0.0),
        )
        board[mode] = calibrate(mode, obj, dev)
        obj["cut"] = board[mode]["cut"]
        heads[mode] = obj
    return dict(
        schema=SCHEMA,
        numpy=np.__version__,
        source=training_info(data, balanced),
        heads=heads,
        board=board,
        selected=pick(board),
    )


def load(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and obj["selected"] == pick(obj["board"])
        and all(obj["heads"][k]["cut"] == obj["board"][k]["cut"] for k in MODES),
        "configuration",
    )
    return {k: Probe(k, obj["heads"][k]) for k in MODES}


def verify(path=MODEL):
    obj = read(path)
    load(obj)
    balanced = "long" in obj["source"]
    data = population(balanced=balanced)
    require(obj["source"] == training_info(data, balanced), "population changed")
    dev = list(development(data["dev"]))
    board = {m: calibrate(m, obj["heads"][m], dev) for m in MODES}
    require(digest(board) == digest(obj["board"]), "development drift")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--first", action="store_true")
    p.add_argument("--path", type=Path)
    a = p.parse_args()
    a.path = a.path or (FIRST if a.first else MODEL)
    if a.fit:
        result = fit(balanced=not a.first)
        if a.path.exists():
            require(digest(result) == digest(read(a.path)), "different weights")
        else:
            save(a.path, result)
    doc = verify(a.path)
    print(doc["selected"], doc["source"])
    for m, b in doc["board"].items():
        print(m, b["cut"], b["screened"], b["channels"], b["raw"])
