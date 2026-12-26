"""Learn support for an explicit current request using paired multilingual contrasts."""

from __future__ import annotations

import argparse
import base64
import math
from collections import Counter
from pathlib import Path

from llmguard.utterance import BUCKETS, bag
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_cooperation_source import VECTOR, vectors
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_history_fit import SPARSE
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_shift_transfer import VECTORS, partitions
from scripts.refund_student import ridge
from scripts.refund_topic import clean
from scripts.refund_transfer_data import save

HEAD = DATA / "refund-cooperation-head.json"
MODES = ("prefix", "full", "both")
SCHEMA = "llmguard.current_request.v1"


def pool():
    rows = vectors()
    old = partitions()
    seen = {signature(clean(before(r.text))) for part in rows.values() for r, _ in part}
    for k, source in (("train", "support"), ("dev", "support_dev")):
        for r, v, _ in old[source]:
            sig = signature(clean(before(r.text)))
            if sig and sig not in seen:
                rows[k].append((r, v))
                seen.add(sig)
    return rows


def source(rows):
    return dict(
        pairs=sha(VECTOR),
        bitext=sha(VECTORS),
        parts={
            k: dict(
                n=len(part),
                count=dict(Counter(r.lang + "_" + r.kind for r, _ in part)),
                inputs=digest([(r.key, r.text, r.gold) for r, _ in part]),
            )
            for k, part in rows.items()
        },
    )


class Support:
    def __init__(self, head):
        self.mode = head["mode"]
        self.cut = head["cut"]
        self.bias = head["bias"]
        self.prefix = SPARSE.unpack(base64.b64decode(head["prefix"], validate=True))
        self.full = PACK.unpack(base64.b64decode(head["full"], validate=True))
        require(
            head["schema"] == SCHEMA
            and self.mode in MODES
            and 0 < self.cut < 1
            and all(math.isfinite(x) for x in (self.bias, *self.prefix, *self.full))
            and (self.mode != "full" or not any(self.prefix))
            and (self.mode != "prefix" or not any(self.full)),
            "current head",
        )

    def score(self, text, v):
        require(text and len(v) == 1024 and abs(math.hypot(*v) - 1) < 1e-4, "invalid features")
        z = math.fsum(a * b for a, b in zip(self.full, v, strict=True))
        x = math.fsum(self.prefix[j] * a for j, a in bag(clean(text)).items())
        return round(self.bias + x + z, 7)


def calibration(head, dev):
    h = Support(head)
    rows = [(r, h.score(before(r.text), v)) for r, v in dev]

    def group(r):
        return r.lang if r.group.startswith(("HS", "GD")) else "support"

    def measure(cut):
        stats = {}
        for name in ("zh", "en", "support"):
            samples = [(r.gold, score >= cut) for r, score in rows if group(r) == name]
            n = sum(y for y, z in samples)
            require(0 < n < len(samples), "dev subset")
            stats[name] = dict(
                n=len(samples),
                positive=n,
                hit=sum(y and z for y, z in samples),
                false=sum(not y and z for y, z in samples),
            )
        return dict(cut=cut, counts=stats)

    return [measure(i / 100) for i in range(30, 96, 5)]


def objective(item):
    c = item["counts"]
    recall = [v["hit"] / v["positive"] for v in c.values()]
    # Demand no errors in either paired language and at most 1% in the topic proxy.
    return (
        c["zh"]["false"] + c["en"]["false"],
        max(0, c["support"]["false"] - 1),
        -min(recall),
        -sum(recall),
        c["support"]["false"],
        -item["cut"],
    )


def pick(grid):
    return min(grid, key=lambda k: objective(min(grid[k], key=objective)))


def fit():
    limit_threads()
    import numpy as np

    rows = pool()
    train = rows["train"]
    x = np.zeros((len(train), BUCKETS + 1024))
    y = np.array([float(r.gold) for r, _ in train])
    for i, (r, v) in enumerate(train):
        for j, val in bag(clean(before(r.text))).items():
            x[i, j] = val
        x[i, BUCKETS:] = v
    weights = {}
    grid = {}
    for mode in MODES:
        a = x.copy()
        if mode == "prefix":
            a[:, BUCKETS:] = 0
        elif mode == "full":
            a[:, :BUCKETS] = 0
        w, b = ridge(a, y)
        del a
        head = dict(
            schema=SCHEMA,
            mode=mode,
            cut=0.5,
            bias=round(float(b), 10),
            prefix=base64.b64encode(SPARSE.pack(*w[:BUCKETS])).decode(),
            full=base64.b64encode(PACK.pack(*w[BUCKETS:])).decode(),
        )
        grid[mode] = calibration(head, rows["dev"])
        head["cut"] = min(grid[mode], key=objective)["cut"]
        weights[mode] = head
    return dict(
        numpy=np.__version__, source=source(rows), selected=pick(grid), grid=grid, heads=weights
    )


def verify(path=HEAD):
    doc = read(path)
    rows = pool()
    require(source(rows) == doc["source"] and set(doc["heads"]) == set(MODES), "data")
    grid = {}
    for mode in MODES:
        head = doc["heads"][mode]
        grid[mode] = calibration(head, rows["dev"])
        require(
            head["mode"] == mode and min(grid[mode], key=objective)["cut"] == head["cut"], "cut"
        )
    require(doc["grid"] == grid and pick(grid) == doc["selected"], "selection")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=HEAD)
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    d = verify(a.path)
    print(d["source"]["parts"], d["selected"])
    for mode in MODES:
        print(mode, min(d["grid"][mode], key=objective))
