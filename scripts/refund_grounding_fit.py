"""Fit five semantic alternatives with order-matched residuals on one frozen Q8 vector."""

from __future__ import annotations

import argparse
import base64
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

from llmguard.utterance import bag
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_grounding_omissions import MORE
from scripts.refund_grounding_rules import inspect_scope, tag
from scripts.refund_grounding_source import CLASSES, FOLDER, VECTORS, vectors
from scripts.refund_intent_data import digest
from scripts.refund_resolver_fit import N as ROLE_DIM
from scripts.refund_resolver_fit import script, terms
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_transfer_data import save

MODEL = FOLDER / "head.json"
INITIAL = FOLDER / "development-omissions.json"
SCHEMA = "llmguard.grounding.v1"
MODES = ("joint", "paired", "lexical", "vector")
SLICES = ("zh", "en", "mixed")
POSITIONS = tuple(
    re.compile(x, re.I)
    for x in (
        r"^(?:the |我|请|麻烦|想|帮我)?\s*\[item\]",
        r"\[item\](?:\s*(?:fee|price|booking|payment|费用|的钱|花费))?$",
        r"(?:on|for|of|my|refund|back|gave|买|订|退|我|要|付|申请).{0,8}\[item\]",
        r"^\s*(?:the )?\[item\].{1,50}(?:我|退|请|帮|麻烦|求|想|退款|i |refund|please)",
        r"(?:退|返还|refund|money back|fee back).{0,20}\[item\]",
        r"(?:退|返还|refund|money back|fee back).{0,40}(?:我想|我还|请|麻烦|要|i (?:want|need|have)|please|help)",
        r"(?:我|请|想|退|求|麻烦|帮我|\bi\b|please|refund).{0,14}(?:退[回还费钱款]|退款|退我|refund(?: me|ed)?|money back)(?:吧|啊| please)?$",
        r"^(?:the |a |an )(?!(?:\[item\]|item|payment|cost|fee|amount|price)\b)",
        r"\b(?:to|for|with|by|as|from)\b.{0,15}\b(?:a|an|the|my|his|her|our)\b(?!\s+\[item\])",
        r"\b(?:could|can|would) (?!i|you|we)|(?:让|给|替|为|帮)(?!我|本人|\[item\])",
        r"(?:有|里|上|中|写|字|句|话|那段|一行|他说|看到|读|念|抄|末尾|正文|摘|发来|标注|注释).{0,16}(?:退|我|请|求|要|想|refund)",
        r"\b(?:left|marked|recorded|note|told|posted|saw|under|word|wrote|starts?|ends?|printed|line|read|put|from|has this|says|saying|wants?|said)\b",
        r"(?:又|没|坏|裂|错|难|不能|断|漏|已经|一直|太|不|掉|了).{0,16}(?:我|退|帮|麻烦|想要|求|refund)",
        r"\b(?:was|is|has|came|arrived|too|broke|broken|went|left|got|out|did|does|wrong|would|didn't|doesn't|not)\b.{0,52}(?:我|退|帮|麻烦|想要|求|i |refund|please)",
        r"^(?:我|请|退|麻烦|想|求|帮我|i(?: |'|’)|please |can i|could you|can you|refund )",
        r"\b(?:to receive|have the|to get|take|keep|name|benefit|for the|for my|of the|for a)\b",
        r"(?:refund|return|back|退|费用|款|钱).{0,25}(?:给|至|让|收|拿|归|撰|填|领|要|替|代|for|to|instead)",
        r"\[item\].{0,40}(?:我|想|请|退|refund|payment|money|fee)",
    )
)
DIM = ROLE_DIM + len(POSITIONS)
WEIGHTS = struct.Struct(f"<{DIM}f")


def features(lead, item):
    marked, _ = tag(lead, item)
    d = terms(marked)
    for j, p in enumerate(POSITIONS):
        if p.search(marked):
            d[ROLE_DIM + j] = 0.36
    # Retain some literal morphology even when an exact item was abstracted.
    for i, x in bag(lead).items():
        d[i] = d.get(i, 0.0) + 0.15 * x
    return d


def decode(key, fmt):
    return fmt.unpack(base64.b64decode(key, validate=True))


class Head:
    def __init__(self, mode, obj):
        self.mode = mode
        self.cut = obj["cut"]
        require(
            mode in MODES
            and set(obj["readouts"]) == set(CLASSES)
            and type(self.cut) is float
            and math.isfinite(self.cut)
            and self.cut >= 0.12,
            "bad model",
        )
        self.params = {}
        for label in CLASSES:
            row = obj["readouts"][label]
            p = decode(row["p"], WEIGHTS)
            v = decode(row["v"], PACK)
            b = row["b"]
            require(
                type(b) is float
                and all(math.isfinite(x) for x in (*p, *v, b))
                and (mode != "vector" or not any(p))
                and (mode != "lexical" or not any(v)),
                "invalid weights",
            )
            self.params[label] = p, v, b

    def score(self, lead, item, v):
        require(
            lead
            and type(v) in (tuple, list)
            and len(v) == 1024
            and all(type(x) in (float, int) and math.isfinite(x) for x in v)
            and abs(math.hypot(*v) - 1) < 1e-4,
            "bad input",
        )
        x = features(lead, item) if self.mode != "vector" else {}
        values = {}
        for label, (p, w, b) in self.params.items():
            z = b + math.fsum(a * p[i] for i, a in x.items())
            if self.mode != "lexical":
                z += math.fsum(a * b for a, b in zip(w, v, strict=True))
            require(math.isfinite(z), "bad readout")
            values[label] = round(z, 7)
        runner = max(CLASSES[1:], key=values.get)
        gap = round(values["request"] - values[runner], 7)
        return dict(
            scores=values, competing=runner, margin=gap, cut=self.cut, passed=gap >= self.cut
        )


def calibrate(mode, obj, dev):
    head = Head(mode, obj)
    raw = []
    accepted = []
    confusion = defaultdict(Counter)
    for r, item, v in dev:
        lead = before(r.text)
        scores = head.score(lead, item, v)
        best = max(CLASSES, key=scores["scores"].get)
        confusion[r.kind][best] += 1
        entry = (script(lead), r.gold, scores["margin"])
        raw.append(entry)
        # Calibrate on every survivor, independent of baseline model scores.
        if not inspect_scope(r.message, item)["hold"]:
            accepted.append(entry)
    high = max(m for _, yes, m in accepted if not yes)
    # Additional deferrals can only tighten the previous combined-development threshold.
    floor = read(INITIAL)["board"][mode]["cut"]
    cut = max(floor, round(high + 0.04, 7))

    def stats(rows):
        return {
            s: dict(
                pos=sum(ok for k, ok, m in rows if k == s),
                neg=sum(not ok for k, ok, m in rows if k == s),
                keep=sum(ok and m >= cut for k, ok, m in rows if k == s),
                wrong=sum(not ok and m >= cut for k, ok, m in rows if k == s),
            )
            for s in SLICES
        }

    return dict(
        cut=cut,
        highest_negative=high,
        previous_floor=floor,
        raw=stats(raw),
        screened=stats(accepted),
        confusion={k: dict(d) for k, d in confusion.items()},
    )


def pick(board):
    def loss(mode):
        stats = board[mode]["screened"].values()
        return (
            sum(x["wrong"] for x in stats),
            -min(x["keep"] / x["pos"] for x in stats),
            -sum(x["keep"] for x in stats),
            sum(x["wrong"] for x in board[mode]["raw"].values()),
        )

    return min(MODES, key=loss)


def combined():
    data = vectors()
    add = vectors(MORE, extra=True)
    seen = set()
    for k, part in data.items():
        part.extend(add[k])
        for r, _item, _ in part:
            sig = normalize(before(r.text))
            require(sig not in seen, "repeated lead " + r.key)
            seen.add(sig)
    return data


def fit():
    limit_threads()
    import numpy as np

    data = combined()
    train = data["train"]
    x = np.zeros((len(train), DIM + 1024), dtype=np.float64)
    y = np.zeros((len(train), len(CLASSES)), dtype=np.float64)
    sets = defaultdict(list)
    for i, (r, item, v) in enumerate(train):
        for j, a in features(before(r.text), item).items():
            x[i, j] = a
        x[i, DIM:] = v
        y[i, CLASSES.index(r.kind)] = 1.0
        sets[r.order].append(i)
    require(all(y[ids].sum(0).min() > 0 for ids in sets.values()), "incomplete order")
    heads = {}
    board = {}
    for mode in MODES:
        check_memory()
        a = x.copy()
        targets = y.copy()
        if mode == "vector":
            a[:, :DIM] = 0
        if mode == "lexical":
            a[:, DIM:] = 0
        if mode == "paired":
            for ids in sets.values():
                a[ids] += x[ids] - x[ids].mean(0)
                targets[ids] += y[ids] - y[ids].mean(0)
        center = a.mean(0)
        a -= center
        gram = a @ a.T
        gram.flat[:: len(gram) + 1] += 0.25
        w = a.T @ np.linalg.solve(gram, targets - targets.mean(0))
        b = targets.mean(0) - center @ w
        del gram, a
        obj = dict(
            cut=0.12,
            readouts={
                label: dict(
                    p=base64.b64encode(WEIGHTS.pack(*w[:DIM, i])).decode(),
                    v=base64.b64encode(PACK.pack(*w[DIM:, i])).decode(),
                    b=round(float(b[i]), 11),
                )
                for i, label in enumerate(CLASSES)
            },
        )
        board[mode] = calibrate(mode, obj, data["dev"])
        obj["cut"] = board[mode]["cut"]
        heads[mode] = obj
    return dict(
        schema=SCHEMA,
        numpy=np.__version__,
        vectors=sha(VECTORS),
        initial=sha(INITIAL),
        omitted=sha(MORE),
        sizes={k: len(v) for k, v in data.items()},
        heads=heads,
        board=board,
        selected=pick(board),
    )


def load_heads(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and obj["selected"] == pick(obj["board"])
        and all(obj["heads"][k]["cut"] == obj["board"][k]["cut"] for k in MODES),
        "model configuration",
    )
    return {mode: Head(mode, obj["heads"][mode]) for mode in MODES}


def verify(path=MODEL):
    doc = read(path)
    load_heads(doc)
    data = combined()
    require(
        doc["vectors"] == sha(VECTORS)
        and doc["initial"] == sha(INITIAL)
        and doc["omitted"] == sha(MORE)
        and doc["sizes"] == {k: len(v) for k, v in data.items()},
        "training data",
    )
    actual = {k: calibrate(k, doc["heads"][k], data["dev"]) for k in MODES}
    require(digest(actual) == digest(doc["board"]), "development scores")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    d = verify(a.path)
    print(d["selected"], d["sizes"], sha(a.path))
    for k, row in d["board"].items():
        print(k, row["cut"], row["screened"], row["raw"])
