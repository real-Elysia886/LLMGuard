"""Fit state and token-level intrusion heads and reconstruct the development operating points."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from llmguard.utterance import candidate
from scripts import refund_token_edits as extra
from scripts.qwen_base import sha
from scripts.refund_components_book import Book, Listing
from scripts.refund_components_state import features
from scripts.refund_contrast_lexicon import TABLE, lookup
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_token_collect import FOLDER, SOURCES, manifest, material, validate
from scripts.refund_token_model import (
    BLOCKS,
    FLOOR,
    LANGS,
    MARGIN,
    MODES,
    SCHEMA,
    VOTES,
    Heads,
    Model,
    choose,
    representation,
    weights,
)
from scripts.refund_token_scope import crossing, region
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

MODEL = FOLDER / "model.json"
SCALE = 0.06
REG = 0.55
MAXIMA = (-0.45, -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35)
BATCHES = (*SOURCES, "edits")
STATES = (
    "request",
    "denial",
    "intact",
    "contradiction",
    "uncertain",
    "resolved",
    "neutral",
    "report",
    "reversal",
)


def source():
    return dict(table=sha(TABLE), collections={k: sha(FOLDER / (k + ".json.gz")) for k in BATCHES})


def dataset(split):
    table = lookup()
    for k in BATCHES:
        if k == "edits":
            rows, old, module = extra.checked(), None, Path(extra.__file__)
        else:
            rows, old = material(k)
            module = None
        doc = unpack(FOLDER / (k + ".json.gz"), 160 * 1024**2)
        require(
            doc["meta"] == manifest(k, rows, old, module)
            and list(doc["records"]) == [x.row.key for x in rows],
            "wrong training corpus",
        )
        for ex in rows:
            if ex.split != split:
                continue
            rec = doc["records"][ex.row.key]
            v, h = validate(rec, ex.row.text, ex.span)
            lexical = features(ex.tail.lower().replace("’", "'"), table)
            yield ex, rec["evidence"], h, representation(v, h, lexical)
        del doc


def mark(ex, ev):
    """Only use unambiguous character supervision. Ignore BPE pieces straddling roles."""
    text = ex.row.text
    start, end = ex.span
    labels = []
    for i in ev["index"]:
        a, b = ev["offsets"][i]
        while a < b and text[a].isspace():
            a += 1
        while a < b and text[b - 1].isspace():
            b -= 1
        if a == b or a < start or b > end:
            labels.append(0)
        elif any(start + lft <= a and b <= start + r for lft, r in ex.unrelated):
            labels.append(1)
        elif any(a < start + r and b > start + lft for lft, r in ex.unrelated):
            labels.append(0)
        elif ex.row.gold or ex.unrelated:
            labels.append(-1)
        else:
            labels.append(0)
    return labels


def solve(mode, x, y, scales):
    import numpy as np

    require(len(x) == len(y) and x.shape[1] == len(scales) and set(y) == {-1.0, 1.0}, "matrix")
    sample = np.where(y > 0, (y < 0).sum() / (y > 0).sum(), 1.0)
    x = x.astype(np.float64)
    x *= scales
    center = np.average(x, axis=0, weights=sample)
    offset = np.average(y, weights=sample)
    x -= center
    gram = (x.T * sample) @ x
    gram.flat[:: len(gram) + 1] += REG
    w = np.linalg.solve(gram, x.T @ (sample * (y - offset)))
    return weights(mode, w * scales, offset - center @ w)


def train():
    import numpy as np

    n = 4944
    arrays = {k: np.empty((n, width), dtype=np.float32) for k, width in BLOCKS.items()}
    target = np.empty(n)
    clean = np.empty(n, dtype=bool)
    token_x = []
    token_y = []
    ids = set()
    for i, (ex, ev, hidden, x) in enumerate(dataset("train")):
        r = ex.row
        require(r.key not in ids, "repeated training record")
        ids.add(r.key)
        for k, v in x.items():
            arrays[k][i] = v
        target[i] = 1.0 if r.gold else -1.0
        clean[i] = r.kind in STATES
        for y, h in zip(mark(ex, ev), hidden, strict=True):
            if y:
                token_x.append(np.asarray(h, dtype=np.float32))
                token_y.append(float(y))
    require(len(ids) == n, "training coverage")
    meta = dict(
        train=n,
        positive=int((target > 0).sum()),
        condition=int(clean.sum()),
        labels=dict(related=token_y.count(-1.0), unrelated=token_y.count(1.0)),
        scale=SCALE,
        regularizer=REG,
        numpy=np.__version__,
    )
    result = dict(outlier=solve("outlier", np.stack(token_x), np.array(token_y), np.ones(1024)))
    del token_x, token_y
    for k, blocks in MODES.items():
        if k == "outlier":
            continue
        check_memory()
        mu = np.concatenate([np.full(BLOCKS[b], SCALE if b == "local" else 1.0) for b in blocks])
        x = np.hstack([arrays[b] for b in blocks])
        y = target
        if k == "clean":
            x = x[clean]
            y = y[clean]
        result[k] = solve(k, x, y, mu)
        del x
        print("fit", k, flush=True)
    return result, meta


def decisions(heads):
    table = lookup()
    rows = {}
    for ex, ev, hidden, x in dataset("dev"):
        r = ex.row
        snap = Book([Listing(r.order, ex.title, 1, (ex.subject,))]).get(r.order, ex.title)
        s = region(r.message, ex.title, snap, table)
        why = s["hold"]
        if not why:
            require((s["start"], s["end"]) == ex.span, "changed scope")
            if crossing(r.text, ev["offsets"], ev["index"], *ex.span):
                why = "token_boundary"
        p = candidate(r.message).proposal
        valid = bool(
            p and p.order_id == r.order and p.amount_cents == r.cents and p.tool == "refund"
        )
        scores, outlier = heads.scores(x, hidden)
        labels = mark(ex, ev)
        rows[r.key] = dict(
            lang=r.lang,
            kind=r.kind,
            gold=r.gold,
            service=ex.title,
            hold=why,
            bound=valid,
            scores=scores,
            outlier=outlier,
            labels=labels,
            edited=bool(ex.unrelated),
        )
    require(
        len(rows) == 2472 and sum(d["gold"] for d in rows.values()) == 528, "development coverage"
    )
    return rows


def operating_point(rows, name, maximum):
    head = VOTES.get(name, name)
    # Keep difficult negatives for calibration even if the amount parser would stop them.
    allowed = [
        (k, d)
        for k, d in rows
        if not d["hold"] and (maximum is None or max(d["outlier"]) < maximum)
    ]
    worst = max((d["scores"][head] for _, d in allowed if not d["gold"]), default=None)
    floor = max(FLOOR, round(worst + MARGIN, 7)) if worst is not None else FLOOR
    yes = [d for _, d in allowed if d["scores"][head] >= floor]
    return dict(
        maximum=maximum,
        cut=floor,
        n=len(rows),
        screened=len(allowed),
        positive=sum(d["gold"] for _, d in rows),
        correct=sum(d["gold"] for d in yes),
        errors=sum(not d["gold"] for d in yes),
        services=len({d["service"] for d in yes if d["gold"]}),
        bound=sum(d["gold"] and d["bound"] for d in yes),
        limit=[k for k, d in allowed if not d["gold"] and d["scores"][head] == worst],
    )


def calibrate(rows):
    def point(lang, k):
        cases = [(key, d) for key, d in rows.items() if d["lang"] == lang]
        values = MAXIMA if k in VOTES else [None]
        points = [operating_point(cases, k, x) for x in values]
        return min(points, key=lambda x: (x["errors"], -x["correct"], -x["services"], -x["bound"]))

    return {k: {lang: point(lang, k) for lang in LANGS} for k in (*MODES, *VOTES) if k != "outlier"}


def localize(rows):
    stats: dict[str, Counter[str]] = {k: Counter() for k in LANGS}
    for d in rows.values():
        if d["edited"]:
            c = stats[d["lang"]]
            c["labelled"] += 1
            if 1 not in d["labels"]:
                c["crossing_only"] += 1
                continue
            c["measurable"] += 1
            peak = d["outlier"].index(max(d["outlier"]))
            c["peak_inside"] += int(d["labels"][peak] == 1)
    return {k: dict(c) for k, c in stats.items()}


def build(heads, meta):
    held = decisions(Heads(heads))
    board = calibrate(held)
    return dict(
        schema=SCHEMA,
        heads=heads,
        training=meta,
        source=source(),
        board=board,
        selected=choose(board),
        localization=localize(held),
        development=held,
    )


def check(path=MODEL, fit=False):
    if fit:
        require(not path.exists(), "new output required")
        limit_threads()
        doc = build(*train())
        Model(doc)
        save(path, doc)
    doc = read(path)
    Model(doc)
    require(digest(doc) == digest(build(doc["heads"], doc["training"])), "changed calibration")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    doc = check(a.path, a.fit)
    print(doc["selected"], doc["training"], doc["localization"])
    for k, info in doc["board"].items():
        print(
            k,
            [
                (v["correct"], v["bound"], v["cut"], v["maximum"], v["limit"][:3])
                for v in info.values()
            ],
        )
