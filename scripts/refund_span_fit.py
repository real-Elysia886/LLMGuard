"""Matched supervision for local evidence and one frozen full-message Q8 embedding."""

from __future__ import annotations

import argparse
import base64
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_contrast_fit import population as previous
from scripts.refund_contrast_lexicon import TABLE, lookup
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_grounding_fit import decode
from scripts.refund_grounding_rules import tag
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_span_features import local, support
from scripts.refund_span_rules import EN_MATCH, ZH_MATCH, partition
from scripts.refund_span_source import FOLDER, VECTORS, fragments, population
from scripts.refund_transfer_data import save

MODEL = FOLDER / "probes.json"
SCHEMA = "llmguard.span.v1"
MODES = ("sentence", "local", "joint", "paired")
BANDS = ("bound", "named", "zh", "en")
LEX = struct.Struct("<167f")


def channel(d):
    if d["channel"] == "bound":
        return "bound"
    if any(p["role"] == "fault" and p["focus"] > p["start"] for p in d["segments"]):
        return "named"
    return d["channel"]


def good_vector(v):
    return (
        type(v) in (list, tuple)
        and len(v) == 1024
        and all(type(a) in (float, int) and math.isfinite(a) for a in v)
        and abs(math.hypot(*v) - 1) < 1e-4
    )


class Probe:
    def __init__(self, k, obj):
        self.v = decode(obj["v"], PACK)
        self.p = decode(obj["p"], LEX)
        self.b = obj["b"]
        self.cuts = obj["cuts"]
        require(
            k in MODES
            and set(self.cuts) == set(BANDS)
            and all(
                type(x) is float and math.isfinite(x)
                for x in (*self.v, *self.p, self.b, *self.cuts.values())
            )
            and all(0 <= x < 100 for x in self.cuts.values())
            and (any(self.v) == (k != "local"))
            and (any(self.p) == (k != "sentence")),
            "invalid probe",
        )

    def score(self, x, v, band):
        require(good_vector(v), "wrong embedding")
        a = math.fsum(w * t for w, t in zip(self.v, v, strict=True))
        b = math.fsum(w * t for w, t in zip(self.p, x, strict=True))
        total = round(a + b + self.b, 7)
        cut = self.cuts[band]
        require(math.isfinite(total), "non-finite score")
        return dict(
            sentence=round(a, 7),
            local=round(b, 7),
            bias=self.b,
            score=total,
            cut=cut,
            passed=total >= cut,
        )


def data():
    # Old study *fitting* data is additional supervision for the sentence head,
    # including catalog-only requests, never the ninth–twelfth study evaluations.
    rows = previous()
    new = population()
    pieces = {r.key: (part, s) for part, r, _, s, _, _ in fragments()}
    for k, part in new.items():
        rows[k].extend(part)
        require(all(pieces[r.key][0] == k for r, _, _ in part), "span metadata")
    return rows, pieces


def features(row, title, pieces, table):
    if row.key in pieces:
        # Use the marked span even for a command that would be stopped in production.
        raw = tag(pieces[row.key][1], title)[0].lower()
        focus = ZH_MATCH.sub("", EN_MATCH.sub("", raw, count=1), count=1).strip()
    else:
        _, focus = partition(row.message, title)
    return local(focus or "", table)


def development(rows, table):
    for r, item, v in rows:
        d, focus = partition(r.message, item)
        if focus is None:
            continue
        p = candidate(r.message).proposal
        if not p or p.tool != "refund" or p.order_id != r.order or p.amount_cents != r.cents:
            continue
        yield r, channel(d), local(focus, table), v, support(focus, table)


def rate(data):
    counts = Counter()
    for r, passed in data:
        counts["positive" if r.gold else "negative"] += 1
        if passed:
            counts["correct" if r.gold else "error"] += 1
    return {k: counts[k] for k in ("positive", "negative", "correct", "error")}


def calibrate(mode, obj, dev):
    head = Probe(mode, obj)
    scores = [(r, b, head.score(x, v, b)["score"], why) for r, b, x, v, why in dev]
    worst = {}
    cuts = {}
    for k in BANDS:
        worst[k] = max(
            (z for r, b, z, why in scores if b == k and not why and not r.gold), default=None
        )
        cuts[k] = max(0.0, round(worst[k] + 0.04, 7) if worst[k] is not None else 0.0)
    rows = [(r, b, not why and z >= cuts[b]) for r, b, z, why in scores]
    return dict(
        cuts=cuts,
        limits=worst,
        host_only=rate((r, True) for r, b, z, why in scores),
        with_support=rate((r, not why) for r, b, z, why in scores),
        all=rate((r, ok) for r, b, ok in rows),
        channel={k: rate((r, ok) for r, b, ok in rows if b == k) for k in BANDS},
        language={k: rate((r, ok) for r, b, ok in rows if r.lang == k) for k in ("zh", "en")},
        fresh=rate((r, ok) for r, b, ok in rows if r.order.startswith("Q")),
    )


def select(board):
    def metric(m):
        d = board[m]
        return (
            d["all"]["error"],
            -min(d["channel"][k]["correct"] for k in ("zh", "en")),
            -d["fresh"]["correct"],
            -d["all"]["correct"],
        )

    return min(("paired", "joint"), key=metric)


def bindings(rows):
    return dict(
        training=sha(VECTORS),
        table=sha(TABLE),
        sets={
            s: dict(
                rows=len(part),
                source=digest(
                    [(vars(r), t, base64.b64encode(PACK.pack(*v)).decode()) for r, t, v in part]
                ),
            )
            for s, part in rows.items()
        },
    )


def fit():
    limit_threads()
    import numpy as np

    rows, pieces = data()
    table = lookup()
    dev = list(development(rows["dev"], table))
    train = rows["train"]
    mat = np.empty((len(train), 1191), dtype=np.float64)
    y = np.empty(len(train), dtype=np.float64)
    matched = defaultdict(list)
    for i, (r, name, v) in enumerate(train):
        mat[i, :1024] = v
        mat[i, 1024:] = features(r, name, pieces, table)
        y[i] = 1.0 if r.gold else -1.0
        if r.order.startswith(("V", "Q")):
            matched[r.order, r.group].append(i)
    require(
        len(matched) == 672
        and all(len(g) in (5, 6) and sum(y[g] > 0) == 1 for g in matched.values()),
        "matching",
    )
    heads = {}
    board = {}
    for mode in MODES:
        check_memory()
        x = mat.copy()
        target = y.copy()
        # Preserve absolute signal in addition to the within-request comparison.
        if mode == "paired":
            for g in matched.values():
                x[g] += mat[g] - mat[g].mean(0)
                target[g] += y[g] - y[g].mean()
        if mode == "local":
            x[:, :1024] = 0
        if mode == "sentence":
            x[:, 1024:] = 0
        x[:, 1024:] *= 0.16
        center = x.mean(0)
        x -= center
        gram = x.T @ x
        gram.flat[:: len(gram) + 1] += 0.65
        w = np.linalg.solve(gram, x.T @ (target - target.mean()))
        bias = target.mean() - center @ w
        w[1024:] *= 0.16
        del x, gram
        obj = dict(
            v=base64.b64encode(PACK.pack(*w[:1024])).decode(),
            p=base64.b64encode(LEX.pack(*w[1024:])).decode(),
            b=round(float(bias), 11),
            cuts=dict.fromkeys(BANDS, 0.0),
        )
        board[mode] = calibrate(mode, obj, dev)
        obj["cuts"] = board[mode]["cuts"]
        heads[mode] = obj
    return dict(
        schema=SCHEMA,
        source=bindings(rows),
        numpy=np.__version__,
        board=board,
        heads=heads,
        selected=select(board),
    )


def load(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and obj["selected"] == select(obj["board"])
        and all(obj["heads"][k]["cuts"] == obj["board"][k]["cuts"] for k in MODES),
        "invalid calibration",
    )
    return {k: Probe(k, obj["heads"][k]) for k in MODES}


def check(path):
    obj = read(path)
    load(obj)
    rows, _ = data()
    require(bindings(rows) == obj["source"], "source changed")
    dev = list(development(rows["dev"], lookup()))
    require(
        digest(obj["board"]) == digest({k: calibrate(k, obj["heads"][k], dev) for k in MODES}),
        "calibration drift",
    )
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        require(not a.path.exists(), "choose a new path")
        a.path.parent.mkdir(exist_ok=True, parents=True)
        save(a.path, fit())
    result = check(a.path)
    print(result["selected"], sha(a.path))
    for k, entry in result["board"].items():
        print(
            k,
            entry["cuts"],
            entry["all"],
            entry["fresh"],
            {m: z["correct"] for m, z in entry["channel"].items()},
        )
