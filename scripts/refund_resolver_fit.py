"""Compare ordinary ridge with within-order contrasts on the identical Q8 vectors."""

from __future__ import annotations

import argparse
import base64
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

from llmguard.utterance import BUCKETS
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_handoff import precheck
from scripts.refund_intent_data import digest
from scripts.refund_resolver_rules import protection
from scripts.refund_resolver_source import EXTRA, vectors
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_speaker_fit import N as OLD
from scripts.refund_speaker_fit import features
from scripts.refund_student import ridge
from scripts.refund_topic import clean
from scripts.refund_transfer_data import save

MODEL = DATA / "refund-resolver-head.json"
MODES = ("prefix", "full", "both", "contrast")
SCHEMA = "llmguard.resolver.v1"
# A grammatical role is a feature, not a claim about the customer account.
SHAPE = tuple(
    re.compile(p, re.I)
    for p in (
        r"(?:代|替|帮|给|为)(?!我|自己|本人|退|款|钱|我家).{1,10}(?:退|要|办|申|钱|返|取|拿|要求)",
        r"(?:退给|返还给|退还给|退回给|交给)(?!我|自己|本人)",
        r"(?:里|中|上|行|字|是|为|写|录|印|见|有|句|着|听|看|说|称|提|抄|念|留).{0,8}(?:我|请|退款|退钱|refund)",
        r"^.{1,22}(?:坏|了|没|错|烂|破|差|太|失|断|漏|裂|短|不|卡|少|丢|难|褪|脏|贵|响|慢|过|还|重).{0,8}(?:我|退|请|想|给|求|帮|麻烦)",
        r"^.{1,24}(?:我想|我要|想要|请|要|麻烦|给我|帮我|求|想|要求|需要|希望)\s*(?:申请|把钱|钱)?\s*(?:退款|退钱|退费|退回|退给我|refund|退还).{0,4}$",
        r"^(?:我|本人|想|请|给我|帮我|麻烦|求)",
        r"(?:本人|退我|给我|我自己|我买|我要|我想|我的|我来)",
        r"(?:句|行|字|话|文|语|说|页|栏目|公告|牌|海报|录|印|念|签|摘|抄|笔记|引|信|单上|图|留言|记录)",
        r"(?<!\w)(?:i|my|please|can i|could i|refund|i['’]d|can you|give me|would you)\b",
        r"^(?:i\b|my\b|please\b|can i\b|could i\b|refund\b|i['’]d|can you|give me|would you)",
        r"\b(?:for|to)\b.+\b(?:for|to)\b|\b(?:a|the|our|my|your)\b.+['’]s\b",
        r"\b(?:text|typed|put|print\w*|contain\w*|mention\w*|emailed|wrote|word\w*|explain\w*|quote\w*|read\w*|hear\w*|phrase|from|saw|see|say\w*|include\w*|screen\w*|line|voice\w*|write\w*)\b",
        r"\b(?:refund|pay|return|reimburse|give)\s+(?:the|our|a|an)\s+\w+(?:\s+\w+)?$",
        r"\b(?:me|my|mine|myself)\b",
        r"\b(?:refund (?:of|for|on)|money back|fee back|refund me|my refund|my \w+ refund)\b",
        r"\b(?:to (?:receive|get|have)|on behalf|in place of|for our|for my|for another)\b",
        r"\b(?:no|not|forget|leave|park|later|off|stop|hold|disregard|suspend|abandon|cancel|revoke|ignore|wait|withdraw)\b|不用|不要|别|算了|撤|取消|暂|缓|停|先|不办",
        r"\b(?:please|want|can i|can you|need|i['’]d)\s+.{0,35}(?:refund|back|退钱|退款)\s*$",
    )
)
N = OLD + len(SHAPE)
LEX = struct.Struct(f"<{N}f")


def terms(lead):
    s = clean(lead)
    result = features(lead)
    for j, a in list(result.items()):
        if j < BUCKETS:
            result[j] = a * 0.55
    for j, rule in enumerate(SHAPE):
        if rule.search(s):
            result[OLD + j] = 0.5
    return result


def script(lead):
    if re.search("[一-鿿]", lead):
        return "mixed" if re.search("[A-Za-z]", lead) else "zh"
    return "en" if re.search("[a-zA-Z]", lead) else "mixed"


class Role:
    def __init__(self, mode, head):
        self.mode = mode
        self.p = LEX.unpack(base64.b64decode(head["p"], validate=True))
        self.w = PACK.unpack(base64.b64decode(head["w"], validate=True))
        self.bias = head["b"]
        self.cuts = head["cuts"]
        require(
            mode in MODES
            and type(self.bias) is float
            and set(self.cuts) == {"zh", "en", "mixed"}
            and all(
                type(x) is float and math.isfinite(x)
                for x in (*self.p, *self.w, *self.cuts.values(), self.bias)
            )
            and self.cuts["mixed"] >= max(self.cuts["zh"], self.cuts["en"])
            and (mode != "prefix" or not any(self.w))
            and (mode != "full" or not any(self.p)),
            "head schema",
        )

    def score(self, lead, v):
        require(lead and len(v) == 1024 and abs(math.hypot(*v) - 1) < 1e-4, "invalid readout")
        score = self.bias
        if self.mode != "full":
            score += math.fsum(self.p[i] * x for i, x in terms(lead).items())
        if self.mode != "prefix":
            score += math.fsum(a * b for a, b in zip(self.w, v, strict=True))
        require(math.isfinite(score), "invalid score")
        score = round(score, 7)
        cut = self.cuts[script(lead)]
        return dict(score=score, cut=cut, passed=score >= cut)


def calibrate(mode, model, rows):
    h = Role(mode, model)
    preds = defaultdict(list)
    all_scores = defaultdict(list)
    for r, v in rows:
        lead = before(r.text)
        value = (r.gold, h.score(lead, v)["score"])
        all_scores[script(lead)].append(value)
        if not protection(r.message) and not precheck(r.text):
            preds[script(lead)].append(value)
    # Calibrate on the risk set that survives both fixed gates. Retain raw
    # counts, including errors on rows where production never reads the head.
    limits = {
        k: max(
            0.0,
            round(
                max(z for gold, z in (p if any(not g for g, z in p) else all_scores[k]) if not gold)
                + 0.05,
                7,
            ),
        )
        for k, p in preds.items()
    }
    require(set(limits) == {"zh", "en", "mixed"}, "incomplete slices")
    limits["mixed"] = max(limits.values())

    def stats(by_script):
        return {
            k: dict(
                pos=sum(g for g, z in p),
                neg=sum(not g for g, z in p),
                keep=sum(g and z >= limits[k] for g, z in p),
                error=sum(not g and z >= limits[k] for g, z in p),
            )
            for k, p in sorted(by_script.items())
        }

    return dict(cuts=limits, stats=stats(preds), raw=stats(all_scores))


def pick(board):
    def loss(mode):
        regions = board[mode]["stats"].values()
        return (
            sum(x["error"] for x in regions),
            -min(x["keep"] / x["pos"] for x in regions),
            -sum(x["keep"] for x in regions),
        )

    return min(("contrast", "both", "full", "prefix"), key=loss)


def fit():
    limit_threads()
    import numpy as np

    rows = vectors(EXTRA, extra=True)
    train = rows["train"]
    x = np.zeros((len(train), N + 1024))
    y = np.array([1.0 if r.gold else -1.0 for r, v in train])
    by_order = defaultdict(list)
    for i, (r, v) in enumerate(train):
        by_order[r.order].append(i)
        for j, a in terms(before(r.text)).items():
            x[i, j] = a
        x[i, N:] = v
    require(all(len(set(y[ids])) == 2 for ids in by_order.values()), "unpaired order")
    heads = {}
    board = {}
    for mode in MODES:
        a = x.copy()
        b = y.copy()
        if mode == "prefix":
            a[:, N:] = 0
        elif mode == "full":
            a[:, :N] = 0
        elif mode == "contrast":
            # Double the within-order residual, retaining between-order effects.
            # Squared loss = ordinary loss + 3x the within-order residual loss.
            for ids in by_order.values():
                a[ids] += x[ids] - x[ids].mean(0)
                b[ids] += y[ids] - y[ids].mean()
        w, bias = ridge(a, b)
        del a
        h = dict(
            p=base64.b64encode(LEX.pack(*w[:N])).decode(),
            w=base64.b64encode(PACK.pack(*w[N:])).decode(),
            b=round(float(bias), 11),
            cuts=dict.fromkeys(("zh", "en", "mixed"), 0.0),
        )
        board[mode] = calibrate(mode, h, rows["dev"])
        h["cuts"] = board[mode]["cuts"]
        heads[mode] = h
    return dict(
        schema=SCHEMA,
        numpy=np.__version__,
        vectors=sha(EXTRA),
        sizes={k: len(p) for k, p in rows.items()},
        heads=heads,
        board=board,
        selected=pick(board),
    )


def verify(path=MODEL):
    model = read(path)
    rows = vectors(EXTRA, extra=True)
    require(
        model["schema"] == SCHEMA
        and model["vectors"] == sha(EXTRA)
        and model["sizes"] == {k: len(p) for k, p in rows.items()}
        and set(model["heads"]) == set(MODES),
        "source",
    )
    board = {k: calibrate(k, h, rows["dev"]) for k, h in model["heads"].items()}
    require(
        digest(board) == digest(model["board"])
        and model["selected"] == pick(board)
        and all(model["heads"][k]["cuts"] == v["cuts"] for k, v in board.items()),
        "thresholds",
    )
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    d = verify(a.path)
    for k, v in d["board"].items():
        print(k, v)
    print("selected", d["selected"])
