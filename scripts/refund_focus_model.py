"""Contrastive verifier of the predicate's Q8 positions. No runtime training dependency."""

from __future__ import annotations

import argparse
import base64
import math
import struct
from pathlib import Path

from scripts.refund_eval import read
from scripts.refund_gguf import limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_sequence_agreement import Agreement, decision, features_for_pair, witness
from scripts.refund_sequence_fit import MODEL as NETWORK
from scripts.refund_sequence_fit import binding, groups
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_eval import require
from scripts.refund_token_collect import Example, manifest, validate
from scripts.refund_token_runtime import HALF, decode, pack
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

MODEL = FOLDER / "focus.json"
SCHEMA = "llmguard.refund.focus.v1"
LAYOUT = struct.Struct("<2048f")
REG = 0.55
MARGIN = 0.05
LANGS = ("zh", "en")


def pool(hidden):
    require(0 < len(hidden) <= 127, "empty predicate")
    avg = tuple(math.fsum(col) / len(hidden) for col in zip(*hidden, strict=True))
    return (*hidden[-1], *avg)


def score(vec, bias, x):
    y = math.fsum(a * b for a, b in zip(vec, x, strict=True)) + bias
    require(math.isfinite(y), "bad focus score")
    return round(y, 7)


def boundary(dev, lang):
    rows = {k: d for k, d in dev.items() if d["lang"] == lang and d["agreed"]}
    bad = {k: d["score"] for k, d in rows.items() if not d["gold"]}
    cut = max(0.0, round(max(bad.values(), default=-MARGIN) + MARGIN, 7))
    return dict(
        n=len(rows),
        controls=len(bad),
        cut=cut,
        correct=sum(d["gold"] and d["score"] >= cut for d in rows.values()),
        errors=sum(x >= cut for x in bad.values()),
        limiting=[k for k in bad if bad[k] == max(bad.values())],
    )


class Focus:
    def __init__(self, doc):
        require(doc["schema"] == SCHEMA and doc["layout"] == ["end", "mean"], "focus version")
        self.vec = LAYOUT.unpack(base64.b64decode(doc["weights"], validate=True))
        self.bias = doc["bias"]
        require(
            all(type(x) is float and math.isfinite(x) for x in (*self.vec, self.bias))
            and any(self.vec)
            and set(doc["board"]) == set(LANGS),
            "focus weights",
        )
        self.cuts = {}
        for lang, values in doc["board"].items():
            require(
                values == boundary(doc["dev"], lang)
                and values["errors"] == 0
                and values["correct"] > 0,
                "focus threshold",
            )
            self.cuts[lang] = values["cut"]

    def judge(self, ev, lang):
        value = score(self.vec, self.bias, pool([decode(v, HALF) for v in ev["hidden"]]))
        cut = self.cuts[lang]
        return dict(score=value, cut=cut, reason=None if value >= cut else "unconfirmed_fault")


def samples():
    for k, items, old, module, path in groups():
        doc = unpack(path, 160 * 1024**2)
        require(
            doc["meta"] == manifest(k, items, old, module)
            and list(doc["records"]) == [x.row.key for x in items],
            "focus source",
        )
        for ex in items:
            r = ex.row
            _, h = validate(doc["records"][r.key], r.text, ex.span)
            yield ex, pool(h)
        del doc


def clean_text(ex):
    # Match only literal deletions, within the very same original utterance frame.
    text = ex.row.text
    for a, b in reversed(ex.unrelated):
        i = ex.span[0]
        text = text[: i + a] + text[i + b :]
    return " ".join(text.split())


def fit():
    limit_threads()
    import numpy as np

    x = np.empty((6096, 2048), dtype="f8")
    dev = np.empty((3048, 2048), dtype="f8")
    train: list[Example] = []
    development: list[Example] = []
    for ex, values in samples():
        a, keys = (x, train) if ex.split == "train" else (dev, development)
        a[len(keys)] = values
        keys.append(ex)
    require((len(train), len(development)) == (6096, 3048), "focus sizes")
    require(not {e.title for e in train} & {e.title for e in development}, "service overlap")
    positives = {(e.row.order, e.row.text): i for i, e in enumerate(train) if e.row.gold}
    pairs = []
    for j, e in enumerate(train):
        if not e.unrelated:
            continue
        i = positives.get((e.row.order, clean_text(e)))
        if i is not None:
            require(not e.row.gold and train[i].subject == e.subject, "bad contrast")
            pairs.append((i, j))
    require(len(pairs) >= 500, "not enough contrasts")
    print("contrast pairs", len(pairs), flush=True)
    # Balanced ridge with an extra squared loss on the clean-minus-inserted difference.
    # The shared intercept cancels in each difference. No service identifier is a feature.
    y = np.array([1.0 if ex.row.gold else -1.0 for ex in train])
    wt = np.where(y > 0, float((y < 0).sum()) / float((y > 0).sum()), 1.0)
    mu = np.average(x, axis=0, weights=wt)
    x -= mu
    i, j = np.asarray(pairs).T
    delta = x[i] - x[j]
    gram = (x.T * wt) @ x + delta.T @ delta
    gram.flat[:: len(gram) + 1] += REG
    w = np.linalg.solve(gram, x.T @ (wt * y) + 2.0 * delta.sum(axis=0))
    raw = pack(w, LAYOUT)
    bias = round(float(-mu @ w), 11)
    rounded = LAYOUT.unpack(base64.b64decode(raw))
    prior = read(NETWORK)["development"]
    signals = features_for_pair()
    rule = Agreement()
    entries = {}
    for e, row in zip(development, dev, strict=True):
        r = e.row
        p = prior[r.key]["predictions"][rule.selected]
        pred = decision(
            p["score"],
            max(p["tags"]),
            witness(signals[r.key]["scores"]),
            rule.cuts[rule.selected][r.lang],
        )
        # Include even dev controls rejected by the parser. Their scores remain visible.
        entries[r.key] = dict(
            lang=r.lang, gold=r.gold, agreed=pred is None, score=score(rounded, bias, row)
        )
    require(len(entries) == len(prior) == len(signals), "focus dev inventory")
    return dict(
        schema=SCHEMA,
        source=binding(),
        train=len(train),
        positives=len(positives),
        pairs=len(pairs),
        pair_hash=digest([(train[i].row.key, train[j].row.key) for i, j in pairs]),
        regularizer=REG,
        margin=MARGIN,
        layout=["end", "mean"],
        weights=raw,
        bias=bias,
        board={lang: boundary(entries, lang) for lang in LANGS},
        dev=entries,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--path", type=Path, default=MODEL)
    args = parser.parse_args()
    data = fit() if args.fit else read(args.path)
    print(data["board"], flush=True)
    Focus(data)
    if args.fit and not args.path.exists():
        save(args.path, data)
    if args.fit:
        require(digest(data) == digest(read(args.path)), "focus serialization drift")
        require(digest(data) == digest(read(MODEL)), "focus refit differs from frozen model")
