"""Small supervised heads over the same Q8 read. No training dependencies on the inference path."""

from __future__ import annotations

import base64
import math
import struct

from scripts.refund_components_state import features
from scripts.refund_shift_eval import require
from scripts.refund_span_fit import good_vector
from scripts.refund_token_runtime import HALF, decode, pack

BLOCKS = {"sentence": 1024, "end": 1024, "mean": 1024, "local": 167}
# The lexical comparator sees exactly the same host-determined predicate.
MODES = {
    "sentence": ("sentence",),
    "local": ("local",),
    "end": ("end",),
    "mean": ("mean",),
    "span": ("end", "mean"),
    "full": ("sentence", "mean", "local"),
    "state": ("end", "mean", "local"),
    "clean": ("end", "mean", "local"),
    "outlier": ("mean",),
}
SCHEMA = "llmguard.token.readouts.v1"
LANGS = ("zh", "en")
# The last two combinations require both an adequate state and an explained span.
VOTES = {"explained": "state", "separate": "clean", "pooled": "span", "context": "full"}
MARGIN = 0.04
FLOOR = 0.03


def fmt(mode):
    return struct.Struct(f"<{sum(BLOCKS[k] for k in MODES[mode])}f")


def weights(mode, w, b):
    return dict(vector=pack(w, fmt(mode)), bias=round(float(b), 11))


def representation(v, hidden, lexical):
    require(good_vector(v) and 0 < len(hidden) <= 127 and len(lexical) == 167, "invalid input")
    avg = tuple(math.fsum(col) / len(hidden) for col in zip(*hidden, strict=True))
    return dict(sentence=v, local=lexical, mean=avg, end=hidden[-1])


class Heads:
    def __init__(self, doc):
        require(set(doc) == set(MODES), "missing model")
        self.values = {}
        for mode, blocks in MODES.items():
            w = doc[mode]
            code = fmt(mode)
            raw = base64.b64decode(w["vector"], validate=True)
            require(len(raw) == code.size, "incorrect dimensions")
            vec = code.unpack(raw)
            b = w["bias"]
            require(
                all(type(x) is float and math.isfinite(x) for x in (b, *vec)),
                "invalid coefficients",
            )
            chunks = {}
            pos = 0
            for k in blocks:
                chunks[k] = vec[pos : pos + BLOCKS[k]]
                require(any(chunks[k]), "missing feature block")
                pos += BLOCKS[k]
            self.values[mode] = (b, chunks)

    def score(self, k, data):
        b, chunks = self.values[k]
        value = b + math.fsum(
            a * x for name, w in chunks.items() for a, x in zip(w, data[name], strict=True)
        )
        require(math.isfinite(value), "invalid prediction")
        return round(value, 7)

    def scores(self, values, hidden):
        main = {k: self.score(k, values) for k in MODES if k != "outlier"}
        outside = [self.score("outlier", dict(mean=h)) for h in hidden]
        return main, outside


def choose(board):
    """Select on development performance, with ties settled by the weaker language and coverage."""

    def rank(name):
        stats = list(board[name].values())
        return (
            sum(x["errors"] for x in stats),
            -min(x["correct"] for x in stats),
            -sum(x["correct"] for x in stats),
            -sum(x["services"] for x in stats),
        )

    return min(VOTES, key=rank)


def vote(name, settings, scores, peak):
    source = VOTES.get(name, name)
    unknown = name in VOTES and peak >= settings["maximum"]
    low = scores[source] < settings["cut"]
    return "unexplained_tokens" if unknown else "uncertain_defect" if low else None


class Model:
    def __init__(self, doc):
        require(
            doc["schema"] == SCHEMA
            and doc["selected"] == choose(doc["board"])
            and set(doc["board"]) == (set(MODES) - {"outlier"}) | set(VOTES),
            "unexpected policy",
        )
        self.selected = doc["selected"]
        self.heads = Heads(doc["heads"])
        self.board = doc["board"]
        for name, entry in self.board.items():
            require(set(entry) == set(LANGS), "incomplete operating point")
            for settings in entry.values():
                cut = settings["cut"]
                ceiling = settings["maximum"]
                require(
                    type(cut) is float
                    and math.isfinite(cut)
                    and cut >= FLOOR
                    and (
                        type(ceiling) is float and math.isfinite(ceiling)
                        if name in VOTES
                        else ceiling is None
                    ),
                    "unsafe cut",
                )

    def judge(self, scope, text, v, ev, table):
        start, end = scope["start"], scope["end"]
        require(
            tuple(ev["span"]) == (start, end) and len(ev["index"]) == len(ev["hidden"]),
            "different span",
        )
        tail = text[start:end].lower().replace("’", "'")
        hidden = [decode(h, HALF) for h in ev["hidden"]]
        values = representation(v, hidden, features(tail, table))
        scores, noise = self.heads.scores(values, hidden)
        peak = max(noise)
        location = ev["index"][noise.index(peak)]
        lang = scope["lang"]
        votes = {k: vote(k, p[lang], scores, peak) for k, p in self.board.items()}
        settings = self.board[self.selected][lang]
        return dict(
            model=self.selected,
            state=VOTES[self.selected],
            cut=settings["cut"],
            maximum=settings["maximum"],
            scores=scores,
            positions=list(ev["index"]),
            outlier=noise,
            peak=location,
            peak_span=list(ev["offsets"][location]),
            votes=votes,
            reason=votes[self.selected],
        )
