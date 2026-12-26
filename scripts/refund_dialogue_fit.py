"""A four-way bilingual classifier for the context preceding a complete request."""

from __future__ import annotations

import argparse
import base64
import math
import re
import struct
from collections import Counter
from pathlib import Path

from llmguard.utterance import BUCKETS, bag
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_cooperation_fit import MODES
from scripts.refund_cooperation_fit import pool as previous
from scripts.refund_data import signature
from scripts.refund_dialogue_source import MISSING, pairs_encoded
from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_student import ridge
from scripts.refund_topic import clean
from scripts.refund_transfer_data import save

MODEL = DATA / "refund-dialogue-head.json"
LABELS = ("request", "history", "withdraw", "other")
FEATURES = tuple(
    re.compile(x, re.I)
    for x in (
        r"我.{0,6}(?:要|想|希望|申请|要求|决定)|\bi (?:want|need|request|ask|am seeking|am requesting)|\bi['’](?:m asking|d like)\b",
        r"(?:想|要|希望|需要|申请|决定|请|麻烦|帮我).{0,10}(?:退|refund|返还)|\b(?:want|need|like|please|seeking|request|asking|issue|give).{0,25}(?:refund|back|退)",
        r"退款|退钱|退还|退回|refund|money back|退费",
        r"钱呢|哪|呢|找|之前|当时|答应|承诺|明明|刚才|等|迟|慢|久|延|丢|消失|无影|没.{0,6}(?:见|来|拿|到|进|收|显|退)|\b(?:where|why|ago|slow|late|delayed|waiting|overdue|expecting|missing|since|still|status|trace|lost|chasing|find|see|emailed|sent|arrive\w*|appear\w*|taking)\b",
        r"别|暂|不用|不想|不退|放弃|忽略|撤|取消|先停|作罢|不再|算了|反悔|\b(?:stop|pause|don't|never|hold|cancel|forget|withdraw|retract|skip|drop|wait|ignore|disregard|against|keep)\b",
        r"别人|教|示例|例子|转述|转发|给了|让我|客服|发来|参考|以下|说明|模板|举例|\b(?:suggest\w*|example|said|told|wrote|template|suggestion|quote\w*|cop\w*|friend|sample|script)\b",
        r"顺便|还要|也要|另外|再帮|改|换|投诉|同时|以及|发票|\b(?:also|another|additionally|exchange|update|change|invoice|complain|replace|as well)\b",
        r"请|麻烦|帮忙|帮我|\b(?:please|could you|can you|kindly)\b",
        r"怎么|如何|什么时候|多少|哪里|吗|是否|\b(?:when|why|how|which|what|where|any)\b",
    )
)
N = BUCKETS + len(FEATURES)
LEX = struct.Struct(f"<{N}f")
REGIONS = ("zh", "en", "mixed", "bitext")


def lexical(text):
    s = clean(text)
    result = bag(s)
    for j, cue in enumerate(FEATURES):
        if cue.search(s):
            result[BUCKETS + j] = 0.5
    return result


def label(r):
    if r.group == "track_refund" or r.kind == "other":
        return "history"
    return r.kind if r.kind in ("request", "withdraw") else "other"


def region(r):
    if r.group.startswith("GW") and int(r.group[2:]) > 24:
        return "mixed"
    return r.lang if r.group.startswith(("GW", "HS", "GT", "GD")) else "bitext"


def pool():
    pairs = pairs_encoded()
    old = previous()
    seen = set()
    parts = {}
    for key in ("train", "dev"):
        parts[key] = []
        for r, v in pairs[key] + old[key]:
            sig = signature(clean(before(r.text)))
            require(sig and sig not in seen, "overlap " + r.key)
            seen.add(sig)
            parts[key].append((r, v))
    return parts


def source(rows):
    return dict(
        complement=sha(MISSING),
        parts={
            k: dict(
                n=len(part),
                counts=dict(Counter(region(r) + "_" + label(r) for r, _ in part)),
                inputs=digest(
                    [
                        (r.key, r.text, label(r), base64.b64encode(PACK.pack(*v)).decode())
                        for r, v in part
                    ]
                ),
            )
            for k, part in rows.items()
        },
    )


class Joint:
    def __init__(self, obj):
        self.cut = obj["cut"]
        self.mode = obj["mode"]
        require(
            obj["labels"] == list(LABELS)
            and self.mode in MODES
            and len(obj["heads"]) == 4
            and type(self.cut) in (int, float)
            and 0 <= self.cut <= 1,
            "joint schema",
        )
        self.weights = []
        for row in obj["heads"]:
            p = LEX.unpack(base64.b64decode(row["prefix"], validate=True))
            q = PACK.unpack(base64.b64decode(row["full"], validate=True))
            b = row["bias"]
            require(
                all(math.isfinite(x) for x in (*p, *q, b))
                and (self.mode != "prefix" or not any(q))
                and (self.mode != "full" or not any(p)),
                "bad joint weights",
            )
            self.weights.append((p, q, b))

    def score(self, text, v):
        require(text and len(v) == 1024 and abs(math.hypot(*v) - 1) < 1e-4, "bad features")
        terms = lexical(text)
        values = []
        for p, q, b in self.weights:
            z = math.fsum(p[j] * a for j, a in terms.items())
            if self.mode != "prefix":
                z += math.fsum(a * w for a, w in zip(v, q, strict=True))
            values.append(round(z + b, 7))
        return dict(logits=values, margin=round(values[0] - max(values[1:]), 7))


def calibrate(head, rows):
    h = Joint(head)
    preds = [(region(r), r.gold, h.score(before(r.text), v)["margin"]) for r, v in rows]

    def count(cut):
        out = {}
        for group in REGIONS:
            scores = [(ok, s >= cut) for tag, ok, s in preds if tag == group]
            n = sum(y for y, z in scores)
            require(0 < n < len(scores), "calibration")
            out[group] = dict(
                n=len(scores),
                positive=n,
                hit=sum(y and z for y, z in scores),
                false=sum(not y and z for y, z in scores),
            )
        return dict(cut=cut, counts=out)

    return [count(i / 100) for i in range(5, 91, 5)]


def key(item):
    rates = [z["hit"] / z["positive"] for z in item["counts"].values()]
    return (
        sum(z["false"] for z in item["counts"].values()),
        -min(rates),
        -sum(rates),
        -item["cut"],
    )


def pick(grid):
    return min(MODES, key=lambda k: key(min(grid[k], key=key)))


def fit():
    limit_threads()
    import numpy as np

    rows = pool()
    train = rows["train"]
    x = np.zeros((len(train), N + 1024))
    y = np.eye(4)[[LABELS.index(label(r)) for r, v in train]]
    for i, (r, v) in enumerate(train):
        for j, z in lexical(before(r.text)).items():
            x[i, j] = z
        x[i, N:] = v
    weights = {}
    board = {}
    for mode in MODES:
        a = x.copy()
        if mode == "prefix":
            a[:, N:] = 0
        if mode == "full":
            a[:, :N] = 0
        w, b = ridge(a, y)
        del a
        head = dict(
            mode=mode,
            labels=list(LABELS),
            cut=0.5,
            heads=[
                dict(
                    bias=round(float(bias), 11),
                    prefix=base64.b64encode(LEX.pack(*col[:N])).decode(),
                    full=base64.b64encode(PACK.pack(*col[N:])).decode(),
                )
                for col, bias in zip(w.T, b, strict=True)
            ],
        )
        board[mode] = calibrate(head, rows["dev"])
        head["cut"] = min(board[mode], key=key)["cut"]
        weights[mode] = head
    return dict(
        schema="llmguard.dialogue.v1",
        source=source(rows),
        numpy=np.__version__,
        heads=weights,
        grid=board,
        selected=pick(board),
    )


def verify(path=MODEL):
    obj = read(path)
    rows = pool()
    require(obj["source"] == source(rows) and set(obj["heads"]) == set(MODES), "training source")
    board = {}
    for m in MODES:
        h = obj["heads"][m]
        board[m] = calibrate(h, rows["dev"])
        require(h["mode"] == m and h["cut"] == min(board[m], key=key)["cut"], "threshold")
    require(board == obj["grid"] and pick(board) == obj["selected"], "changed selection")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=MODEL)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    obj = verify(a.path)
    print(obj["source"]["parts"], obj["selected"])
    for m in MODES:
        print(m, min(obj["grid"][m], key=key))
