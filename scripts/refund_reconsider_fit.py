"""Learn a second opinion about current intent, independent of the application-role cutoff."""

from __future__ import annotations

import argparse
import base64
import math
import struct
from collections import Counter
from pathlib import Path

from llmguard.utterance import BUCKETS
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_dialogue_fit import FEATURES, lexical
from scripts.refund_dialogue_fit import pool as context_pool
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_handoff import precheck
from scripts.refund_intent_data import digest
from scripts.refund_reconsider_rules import defer
from scripts.refund_resolver_fit import N as ROLE_DIM
from scripts.refund_resolver_fit import script, terms
from scripts.refund_resolver_rules import protection
from scripts.refund_resolver_source import EXTRA, vectors
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_transfer_data import save

FOLDER = DATA / "reconsider"
MODEL = FOLDER / "head.json"
MODES = ("both", "prefix", "full")
SLICES = ("zh", "en", "mixed")
SCHEMA = "llmguard.reconsider.v1"
N = ROLE_DIM + len(FEATURES)
LEX = struct.Struct(f"<{N}f")


def pool():
    seen = set()
    keys = set()
    rows = {"train": [], "dev": []}
    for data in (context_pool(), vectors(EXTRA, extra=True)):
        for split, part in data.items():
            for r, v in part:
                sig = normalize(before(r.text))
                require(sig and sig not in seen and r.key not in keys, "repeated prefix " + r.key)
                seen.add(sig)
                keys.add(r.key)
                rows[split].append((r, v))
    return rows


def fingerprint(rows):
    return {
        k: dict(
            n=len(part),
            kinds=dict(Counter(r.kind for r, v in part)),
            inputs=digest([(vars(r), base64.b64encode(PACK.pack(*v)).decode()) for r, v in part]),
        )
        for k, part in rows.items()
    }


def features(text):
    x = terms(text)
    for j, a in lexical(text).items():
        if j >= BUCKETS:
            x[ROLE_DIM + j - BUCKETS] = a
    return x


class Intent:
    def __init__(self, mode, obj):
        self.p = LEX.unpack(base64.b64decode(obj["p"], validate=True))
        self.w = PACK.unpack(base64.b64decode(obj["w"], validate=True))
        self.bias = obj["bias"]
        self.cut = obj["cut"]
        self.mode = mode
        require(
            mode in MODES
            and type(self.cut) is float
            and type(self.bias) is float
            and all(math.isfinite(x) for x in (*self.p, *self.w, self.bias, self.cut))
            and self.cut >= 0.20
            and (mode != "full" or not any(self.p))
            and (mode != "prefix" or not any(self.w)),
            "invalid intent head",
        )

    def score(self, lead, v):
        require(lead and len(v) == 1024 and abs(math.hypot(*v) - 1) < 1e-4, "invalid sample")
        z = self.bias
        if self.mode != "full":
            z += math.fsum(self.p[j] * a for j, a in features(lead).items())
        if self.mode != "prefix":
            z += math.fsum(a * b for a, b in zip(self.w, v, strict=True))
        require(math.isfinite(z), "nonfinite score")
        s = round(z, 7)
        return dict(score=s, cut=self.cut, passed=s >= self.cut)


def calibrate(mode, model, dev):
    head = Intent(mode, model)
    raw = []
    allowed = []
    for r, v in dev:
        lead = before(r.text)
        row = (r.gold, script(lead), head.score(lead, v)["score"])
        raw.append(row)
        if not (precheck(r.text) or protection(r.message) or defer(r.message)):
            allowed.append(row)
    # One global operating point. Do not use whether the role classifier passes,
    # or select on the more favorable subset of actual disagreements.
    cut = max(0.20, round(max(s for g, _, s in allowed if not g) + 0.05, 7))

    def stats(rows):
        return {
            region: dict(
                pos=sum(g for g, k, s in rows if k == region),
                neg=sum(not g for g, k, s in rows if k == region),
                keep=sum(g and s >= cut for g, k, s in rows if k == region),
                wrong=sum(not g and s >= cut for g, k, s in rows if k == region),
            )
            for region in SLICES
        }

    return dict(cut=cut, raw=stats(raw), screened=stats(allowed))


def select(board):
    def loss(mode):
        v = board[mode]["screened"].values()
        return (
            sum(x["wrong"] for x in v),
            -min(x["keep"] / x["pos"] for x in v),
            -sum(x["keep"] for x in v),
            sum(x["wrong"] for x in board[mode]["raw"].values()),
        )

    return min(MODES, key=loss)


def fit():
    limit_threads()
    import numpy as np

    rows = pool()
    train = rows["train"]
    source = fingerprint(rows)
    # Accumulate the two Gram matrices separately. This avoids allocating a
    # second dense copy of the whole feature matrix for every ablation.
    a = np.zeros((len(train), N), dtype=np.float32)
    b = np.empty((len(train), 1024), dtype=np.float32)
    y = np.empty(len(train), dtype=np.float64)
    for i, (r, v) in enumerate(train):
        for j, val in features(before(r.text)).items():
            a[i, j] = val
        b[i] = v
        y[i] = 1.0 if r.gold else -1.0
    del train
    center_a = a.mean(0, dtype=np.float64)
    center_b = b.mean(0, dtype=np.float64)
    a -= center_a
    b -= center_b
    check_memory()
    left = a @ a.T
    right = b @ b.T
    heads = {}
    board = {}
    for m in MODES:
        check_memory()
        gram = (left if m != "full" else right).astype(np.float64)
        if m == "both":
            gram += right
        gram.flat[:: len(gram) + 1] += 0.1
        alpha = np.linalg.solve(gram, y - y.mean()).astype(np.float32)
        del gram
        p = a.T @ alpha if m != "full" else np.zeros(N)
        w = b.T @ alpha if m != "prefix" else np.zeros(1024)
        h = dict(
            p=base64.b64encode(LEX.pack(*p)).decode(),
            w=base64.b64encode(PACK.pack(*w)).decode(),
            bias=round(float(y.mean() - center_a @ p - center_b @ w), 11),
            cut=0.20,
        )
        board[m] = calibrate(m, h, rows["dev"])
        h["cut"] = board[m]["cut"]
        heads[m] = h
        print(m, board[m], flush=True)
    return dict(
        schema=SCHEMA,
        numpy=np.__version__,
        source=source,
        heads=heads,
        board=board,
        selected=select(board),
    )


def load_heads(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and obj["selected"] == select(obj["board"])
        and all(obj["heads"][k]["cut"] == obj["board"][k]["cut"] for k in MODES),
        "intent configuration",
    )
    return {m: Intent(m, obj["heads"][m]) for m in MODES}


def verify(path=MODEL):
    obj = read(path)
    load_heads(obj)
    rows = pool()
    require(fingerprint(rows) == obj["source"], "training data")
    board = {m: calibrate(m, obj["heads"][m], rows["dev"]) for m in MODES}
    require(digest(board) == digest(obj["board"]), "calibration")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        a.path.parent.mkdir(exist_ok=True, parents=True)
        save(a.path, fit())
    d = verify(a.path)
    print("selected", d["selected"], d["source"], sha(a.path))
