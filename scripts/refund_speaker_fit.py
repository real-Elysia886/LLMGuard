"""Fit one scalar speaker readout per ablation using train rows and select on dev."""

from __future__ import annotations

import argparse
import base64
import math
import re
import struct
from pathlib import Path

from llmguard.utterance import BUCKETS, bag
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_speaker_source import VECTORS, encoded
from scripts.refund_student import ridge
from scripts.refund_topic import clean
from scripts.refund_transfer_data import save

HEAD = DATA / "refund-speaker-head.json"
MODES = ("prefix", "full", "both")
# Generic position / argument shape cues. The topic and order identities are not features.
CUES = tuple(
    re.compile(x, re.I)
    for x in (
        r"^(?:我(?:自己|本人)?(?:想|要|需要|要求|希望|申请|现在|决定)|请|给我|帮我|麻烦|想|求|i(?:\b|['’])|please|can i|could i|give me|refund me)",
        r"(?<!^)(?:我(?:想|要|需要|要求|希望|申请|现在)|\bi (?:want|need|request|would)|\bi['’]d like)",
        r"^.{2,}(?:我(?:想|要|要求|申请|需要)|\bi (?:want|need|request|would))",
        r"[，,]\s*(?:我|请|麻烦|想|给我)|\b(?:so|because)\b",
        r"(?:帮|替|给|代|为)(?!我).{1,12}(?:退|申请|要求)|退给(?!我)",
        r"我.{1,9}(?:替|帮|给|为|代)(?!我)|我(?:帮|代|为|替)",
        r"[^我]的.{0,8}(?:里|中|上|有)|(?:里|中|上|是).{0,6}我",
        r"^the .+\b(?:i|please)\b|\b(?:my|the|a|an|our)\s+\w+['’]s\b",
        r"\b(?:refund|money back|reimbursement)\s+(?:on|for|to)\s+(?:the|a|an|my|our)\b",
        r"\bfor .+\bfor\b|\b(?:our|their|her|his)\b",
        r"\b(?:i|please|can you)\b.+\b(?:refund|back)$",
        r"\b(?:refund me|my money|refund my)\b|退给我|给我退|钱退回",
        r"(?:退款|退钱|钱|费)$",
    )
)
N = BUCKETS + len(CUES)
LEX = struct.Struct(f"<{N}f")
GRID = tuple(i / 40 for i in range(-10, 41))


def features(text):
    s = clean(text)
    terms = bag(s)
    for i, cue in enumerate(CUES):
        if cue.search(s):
            terms[BUCKETS + i] = 0.25
    return terms


class Speaker:
    def __init__(self, head):
        self.mode = head["mode"]
        self.cut = head["cut"]
        self.p = LEX.unpack(base64.b64decode(head["prefix"], validate=True))
        self.w = PACK.unpack(base64.b64decode(head["full"], validate=True))
        self.b = head["bias"]
        require(
            self.mode in MODES
            and type(self.cut) is float
            and self.cut in GRID
            and type(self.b) is float
            and all(math.isfinite(x) for x in (*self.p, *self.w, self.b))
            and (self.mode != "prefix" or not any(self.w))
            and (self.mode != "full" or not any(self.p)),
            "invalid speaker head",
        )

    def score(self, lead, vector):
        require(
            lead and len(vector) == 1024 and abs(math.hypot(*vector) - 1) < 1e-4,
            "invalid speaker inputs",
        )
        z = self.b
        if self.mode != "full":
            z += math.fsum(self.p[j] * a for j, a in features(lead).items())
        if self.mode != "prefix":
            z += math.fsum(a * b for a, b in zip(self.w, vector, strict=True))
        require(math.isfinite(z), "nonfinite score")
        return round(z, 7)


def calibrate(head, rows):
    model = Speaker(head)
    preds = [(r.lang, r.kind, model.score(before(r.text), v)) for r, v in rows]
    grid = []
    for cut in GRID:
        board = {}
        for lang in ("zh", "en"):
            by = {
                g: [z for label, kind, z in preds if label == lang and kind == g]
                for g in ("request", "relay", "retold")
            }
            require(all(by.values()), "empty slice")
            board[lang] = {g: sum(z >= cut for z in scores) for g, scores in by.items()}
            board[lang]["positive"] = len(by["request"])
            board[lang]["negative"] = len(by["relay"]) + len(by["retold"])
        grid.append(dict(cut=cut, languages=board))
    return grid


def quality(row):
    values = row["languages"].values()
    return (
        sum(x["relay"] + x["retold"] for x in values),
        -min(x["request"] / x["positive"] for x in values),
        -sum(x["request"] for x in values),
    )


def best(grid):
    best_key = min(map(quality, grid))
    ties = [row for row in grid if quality(row) == best_key]
    return ties[len(ties) // 2]


def thresholds(grid):
    """Preserve the pooled cutoff and calibrate within script for the chosen policy."""
    values = {"pooled": best(grid)["cut"]}
    for lang in ("zh", "en"):
        sub = [dict(cut=row["cut"], languages={lang: row["languages"][lang]}) for row in grid]
        values[lang] = best(sub)["cut"]
    return values


def select_cut(lead, values):
    # Test-set language tags are unavailable to the agent. Mixed-script inputs
    # use the stricter dev threshold, not the estimated majority language.
    if re.search("[一-鿿]", lead):
        if re.search("[A-Za-z]", lead):
            return max(values.values())
        return values["zh"]
    if re.search("[A-Za-z]", lead):
        return values["en"]
    return max(values.values())


def per_script(board):
    out = {}
    for mode, grid in board.items():
        cuts = thresholds(grid)
        out[mode] = dict(
            cuts=cuts,
            languages={
                lang: next(row["languages"][lang] for row in grid if row["cut"] == cuts[lang])
                for lang in ("zh", "en")
            },
        )
    return out


def pick(board):
    # Prefer the combined features on an exact tie. The comparison is locked
    # before collecting any new evaluation scores.
    tuned = per_script(board)
    return min(("both", "full", "prefix"), key=lambda k: quality(tuned[k]))


def source(rows):
    return dict(
        vectors=sha(VECTORS),
        parts={
            k: dict(n=len(part), ordered=digest([(r.key, r.text, r.kind) for r, v in part]))
            for k, part in rows.items()
        },
    )


def fit():
    limit_threads()
    import numpy as np

    rows = encoded()
    train = rows["train"]
    x = np.zeros((len(train), N + 1024))
    y = np.asarray([1.0 if r.gold else -1.0 for r, v in train])
    for i, (r, v) in enumerate(train):
        for j, c in features(before(r.text)).items():
            x[i, j] = c
        x[i, N:] = v
    heads = {}
    board = {}
    for mode in MODES:
        a = x.copy()
        if mode == "prefix":
            a[:, N:] = 0.0
        if mode == "full":
            a[:, :N] = 0.0
        w, b = ridge(a, y)
        del a
        head = dict(
            mode=mode,
            cut=0.0,
            bias=round(float(b), 11),
            prefix=base64.b64encode(LEX.pack(*w[:N])).decode(),
            full=base64.b64encode(PACK.pack(*w[N:])).decode(),
        )
        board[mode] = calibrate(head, rows["dev"])
        head["cut"] = best(board[mode])["cut"]
        heads[mode] = head
    return dict(
        schema="llmguard.speaker.v2",
        per_script=per_script(board),
        numpy=np.__version__,
        source=source(rows),
        heads=heads,
        grid=board,
        selected=pick(board),
    )


def verify(path=HEAD):
    obj = read(path)
    rows = encoded()
    require(
        obj["schema"] == "llmguard.speaker.v2"
        and obj["source"] == source(rows)
        and set(obj["heads"]) == set(MODES),
        "training source",
    )
    board = {}
    for k, h in obj["heads"].items():
        board[k] = calibrate(h, rows["dev"])
        require(k == h["mode"] and h["cut"] == best(board[k])["cut"], "different threshold")
    require(
        board == obj["grid"]
        and obj["per_script"] == per_script(board)
        and obj["selected"] == pick(board),
        "selection",
    )
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=HEAD)
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    doc = verify(a.path)
    print(doc["selected"])
    for k in MODES:
        print(k, best(doc["grid"][k]))
