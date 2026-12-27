"""Fit a predicate readout with and without same-request pair differences."""

from __future__ import annotations

import argparse
import base64
import math
from collections import Counter, defaultdict
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_components_source import FOLDER, KINDS, VECTORS, pieces, samples, vectors
from scripts.refund_contrast_lexicon import TABLE, lookup
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_span_features import local
from scripts.refund_span_fit import BANDS, LEX, MODES, Probe
from scripts.refund_transfer_data import save

MODEL = FOLDER / "heads.json"
SCHEMA = "llmguard.components.heads.v1"
LANGS = ("zh", "en")
SCALE = 0.075
REG = 0.35
BUFFER = 0.025


def dataset():
    blocks = vectors(VECTORS, samples)
    table = lookup()
    tails = {r.key: tail for _, r, _, _, tail in pieces()}
    rows = {
        part: [(r, local(tails[r.key], table), v) for r, _, v in data]
        for part, data in blocks.items()
    }
    return rows, dict(
        vectors=sha(VECTORS),
        table=sha(TABLE),
        samples=digest([(r.key, x) for part in rows.values() for r, x, _ in part]),
    )


def calibrate(k, doc, dev):
    """Conservative threshold per language, even before upstream vetoes."""
    head = Probe(k, doc)
    scores = [(r, head.score(x, v, r.lang)["score"]) for r, x, v in dev]
    worst = {lang: max(z for r, z in scores if not r.gold and r.lang == lang) for lang in LANGS}
    cuts = dict.fromkeys(BANDS, 0.0)
    cuts.update({lang: max(0.0, round(v + BUFFER, 7)) for lang, v in worst.items()})
    by_lang = {}
    for lang in LANGS:
        sub = [(r, z) for r, z in scores if r.lang == lang]
        passed = [r for r, z in sub if z >= cuts[lang]]
        correct = [r for r in passed if r.gold]
        by_lang[lang] = dict(
            n=len(sub),
            positive=sum(r.gold for r, z in sub),
            correct=len(correct),
            error=len(passed) - len(correct),
            services=len({r.order for r in correct}),
            before=dict(Counter(r.kind for r, z in sub if z >= 0)),
            worst=[r.key for r, z in sub if not r.gold and z == worst[lang]],
        )
    return dict(cuts=cuts, limits=worst, language=by_lang, scores={r.key: z for r, z in scores})


def select(board):
    def key(k):
        entries = list(board[k]["language"].values())
        return (
            sum(s["error"] for s in entries),
            -min(s["correct"] for s in entries),
            -sum(s["services"] for s in entries),
            -sum(s["correct"] for s in entries),
        )

    return min(("joint", "paired"), key=key)


def fit():
    limit_threads()
    import numpy as np

    rows, meta = dataset()
    mat = np.empty((len(rows["train"]), 1191), dtype=np.float64)
    y = np.empty(len(mat), dtype=np.float64)
    pairs = defaultdict(list)
    for i, (r, x, v) in enumerate(rows["train"]):
        mat[i, :1024] = v
        mat[i, 1024:] = x
        y[i] = 1.0 if r.gold else -1.0
        pairs[r.group].append(i)
    require(
        len(pairs) == 192
        and all(len(ix) == len(KINDS) and (y[ix] > 0).sum() == 1 for ix in pairs.values()),
        "group alignment",
    )
    # Give the six alternatives together the weight of one genuine complaint.
    weights = np.where(y > 0, len(KINDS) - 1, 1)
    result = {}
    board = {}
    for mode in MODES:
        check_memory()
        x = mat.copy()
        t = y.copy()
        if mode == "paired":
            for ix in pairs.values():
                x[ix] += mat[ix] - mat[ix].mean(0)
                t[ix] += y[ix] - y[ix].mean()
        if mode == "sentence":
            x[:, 1024:] = 0
        if mode == "local":
            x[:, :1024] = 0
        x[:, 1024:] *= SCALE
        center = np.average(x, axis=0, weights=weights)
        offset = np.average(t, weights=weights)
        x -= center
        gram = (x.T * weights) @ x
        gram.flat[:: len(gram) + 1] += REG
        w = np.linalg.solve(gram, x.T @ (weights * (t - offset)))
        bias = float(offset - center @ w)
        w[1024:] *= SCALE
        obj = dict(
            v=base64.b64encode(PACK.pack(*w[:1024])).decode(),
            p=base64.b64encode(LEX.pack(*w[1024:])).decode(),
            b=round(bias, 11),
            cuts=dict.fromkeys(BANDS, 0.0),
        )
        board[mode] = calibrate(mode, obj, rows["dev"])
        obj["cuts"] = board[mode]["cuts"]
        result[mode] = obj
    return dict(
        schema=SCHEMA,
        source=meta,
        numpy=np.__version__,
        board=board,
        heads=result,
        selected=select(board),
    )


def load(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and all(
            obj["heads"][k]["cuts"] == obj["board"][k]["cuts"]
            and all(math.isfinite(x) for x in obj["board"][k]["limits"].values())
            for k in MODES
        )
        and obj["selected"] == select(obj["board"]),
        "invalid predicate model",
    )
    return {k: Probe(k, obj["heads"][k]) for k in MODES}


def check(path=MODEL):
    obj = read(path)
    load(obj)
    rows, meta = dataset()
    require(
        meta == obj["source"]
        and digest(obj["board"])
        == digest({k: calibrate(k, obj["heads"][k], rows["dev"]) for k in MODES}),
        "predicate calibration drift",
    )
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        require(not a.path.exists(), "fresh output required")
        save(a.path, fit())
    doc = check(a.path)
    print(doc["selected"], sha(a.path))
    for key, d in doc["board"].items():
        print(
            key,
            d["cuts"],
            [(k, v["correct"], v["error"], v["services"]) for k, v in d["language"].items()],
        )
