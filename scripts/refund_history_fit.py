"""New two-class veto, using an existing Q8 vector and/or a sparse prefix.

The BANKING77 train rows promoted from trial three are ineligible as fresh
evidence. No official test row or new authored phrase enters the fit.
"""

from __future__ import annotations

import argparse
import base64
import math
import re
import struct
from collections import Counter
from pathlib import Path

from llmguard.utterance import BUCKETS, bag, mask, normalize
from scripts.refund_alignment import before
from scripts.refund_alignment_data import BANK, NEAR
from scripts.refund_alignment_eval import TRIAL as SOURCE
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_shift_transfer import partitions
from scripts.refund_student import ridge
from scripts.refund_topic import clean
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import attach, save
from scripts.refund_transfer_testset import LABELS

MODEL = DATA / "refund-history-head.json"
SPARSE = struct.Struct(f"<{BUCKETS}f")
MODES = ("prefix", "full", "both")
SCHEMA = "llmguard.status.v1"


def pool():
    parts = partitions()
    rows = dict(train=[], dev=[])
    for name, key in (("support", "train"), ("support_dev", "dev")):
        for r, v, _ in parts[name]:
            if r.group in ("get_refund", "track_refund"):
                rows[key].append(
                    ("support", r.key, clean(before(r.text)), v, int(r.group == "track_refund"))
                )
    records = unpack(SOURCE)["records"]
    for row in read(BANK)["rows"]:
        label = row["intent"]
        if label not in (NEAR, LABELS[0]):
            continue
        i = row["row"]
        key = ("RH" if label == NEAR else "RP") + f"{i:05}"
        saved = records[key]
        if not saved["calls"]:
            continue
        text = attach(
            re.sub(r"\d+", "number", " ".join(row["text"].split())), f"RM{i:05}", 7 + i * 19 % 41
        )
        prefix = clean(before(mask(normalize(text))))
        x = PACK.unpack(base64.b64decode(saved["vector"], validate=True))
        split = "dev" if i % 5 == 0 else "train"
        rows[split].append(("bank", key, prefix, x, int(label == NEAR)))
    seen = set()
    for part in rows.values():
        for _tag, key, text, v, _y in part:
            sig = signature(text)
            require(
                sig and sig not in seen and abs(math.hypot(*v) - 1) < 1e-4,
                "duplicate or corrupt: " + key,
            )
            seen.add(sig)
    return rows


def metadata(rows):
    return {
        k: dict(
            n=len(vs),
            count=dict(Counter(f"{x[0]}_{x[4]}" for x in vs)),
            source=digest(
                [(s, k, t, base64.b64encode(PACK.pack(*v)).decode(), y) for s, k, t, v, y in vs]
            ),
        )
        for k, vs in rows.items()
    }


class Veto:
    def __init__(self, obj):
        self.mode = obj["mode"]
        self.cut = obj["threshold"]
        self.bias = obj["bias"]
        self.w = SPARSE.unpack(base64.b64decode(obj["prefix"], validate=True))
        self.q = PACK.unpack(base64.b64decode(obj["full"], validate=True))
        require(
            obj["schema"] == SCHEMA
            and self.mode in MODES
            and 0 < self.cut < 1
            and all(math.isfinite(x) for x in (*self.w, *self.q, self.bias)),
            "status head",
        )
        require(
            (self.mode != "prefix" or not any(self.q)) and (self.mode != "full" or not any(self.w)),
            "ablation",
        )

    def score(self, prefix, v):
        require(prefix and len(v) == 1024 and abs(math.hypot(*v) - 1) < 1e-4, "bad history input")
        lexical = (
            0
            if self.mode == "full"
            else math.fsum(self.w[i] * x for i, x in bag(clean(prefix)).items())
        )
        full = math.fsum(a * b for a, b in zip(self.q, v, strict=True))
        result = round(lexical + full + self.bias, 7)
        require(math.isfinite(result), "bad status score")
        return result


def calibrate(obj, dev):
    head = Veto(obj)
    sets = {
        s: [(head.score(t, v), y) for src, _, t, v, y in dev if src == s]
        for s in ("bank", "support")
    }

    def measure(cut):
        stats = {}
        for tag, rows in sets.items():
            stats[tag] = dict(
                history=sum(ok for z, ok in rows),
                requests=sum(1 - ok for z, ok in rows),
                hit=sum(z >= cut and ok for z, ok in rows),
                lost=sum(z >= cut and not ok for z, ok in rows),
            )
        return dict(cut=cut, counts=stats)

    return [measure(i / 100) for i in range(20, 91, 5)]


def objective(item):
    values = list(item["counts"].values())
    rate = [z["lost"] / z["requests"] for z in values]
    recall = [z["hit"] / z["history"] for z in values]
    return (max(rate) > 0.05, -sum(recall), sum(rate), -item["cut"])


def fit():
    limit_threads()
    import numpy as np

    rows = pool()
    data = rows["train"]
    x = np.zeros((len(data), BUCKETS + 1024))
    y = np.zeros(len(data))
    for i, (_, _, t, v, truth) in enumerate(data):
        for k, z in bag(t).items():
            x[i, k] = z
        x[i, BUCKETS:] = v
        y[i] = truth
    weights = []
    board = {}
    for mode in MODES:
        a = x.copy()
        if mode == "prefix":
            a[:, BUCKETS:] = 0
        if mode == "full":
            a[:, :BUCKETS] = 0
        w, b = ridge(a, y)
        del a
        head = dict(
            schema=SCHEMA,
            mode=mode,
            threshold=0.5,
            bias=round(float(b), 10),
            prefix=base64.b64encode(SPARSE.pack(*w[:BUCKETS])).decode(),
            full=base64.b64encode(PACK.pack(*w[BUCKETS:])).decode(),
        )
        board[mode] = calibrate(head, rows["dev"])
        choice = min(board[mode], key=objective)
        head["threshold"] = choice["cut"]
        weights.append(head)
    choice = min(weights, key=lambda h: objective(min(board[h["mode"]], key=objective)))
    return dict(
        numpy=np.__version__,
        data=metadata(rows),
        grid=board,
        weights=weights,
        selected=choice["mode"],
    )


def model(obj):
    choices = {x["mode"]: x for x in obj["weights"]}
    return Veto(choices[obj["selected"]])


def verify(path=MODEL):
    obj = read(path)
    rows = pool()
    require(
        obj["data"] == metadata(rows) and [h["mode"] for h in obj["weights"]] == list(MODES),
        "fit inventory",
    )
    for h in obj["weights"]:
        grid = calibrate(h, rows["dev"])
        require(
            digest(grid) == digest(obj["grid"][h["mode"]])
            and h["threshold"] == min(grid, key=objective)["cut"],
            "calibration",
        )
    selected = min(MODES, key=lambda m: objective(min(obj["grid"][m], key=objective)))
    require(obj["selected"] == selected, "head selection")
    return model(obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    h = verify(a.path)
    d = read(a.path)
    print(d["data"], h.mode, h.cut)
    for mode in MODES:
        print(mode, min(d["grid"][mode], key=objective))
