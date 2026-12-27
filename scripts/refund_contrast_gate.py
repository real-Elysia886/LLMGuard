"""Calibrate once by evidence available to the host. No new weights or blind cases here."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_contrast_features import signals
from scripts.refund_contrast_fit import (
    FORMER,
    MODEL,
    MODES,
    SLICES,
    load,
    pick,
    population,
)
from scripts.refund_contrast_lexicon import TABLE, lookup
from scripts.refund_contrast_scope import evidence
from scripts.refund_contrast_source import FOLDER
from scripts.refund_eval import read
from scripts.refund_grounding_fit import load_heads
from scripts.refund_grounding_rules import inspect_scope
from scripts.refund_intent_data import digest
from scripts.refund_resolver_fit import script
from scripts.refund_shift_eval import require
from scripts.refund_transfer_data import save

GATE = FOLDER / "calibration.json"
STRATA = ("covered", "named", "chinese", "english")
SCHEMA = "llmguard.contrast.gate.v1"


def support(g, channel):
    joint = g["joint"]["margin"] >= 0
    vector = g["vector"]["margin"] >= 0.12
    # Only the new Q8/lexical readout is required where all words are
    # independently accounted for by the order title and payment terms.
    if channel == "covered":
        return True
    if channel == "named":
        return joint or vector
    return joint and vector


def cases():
    heads = load(read(MODEL))
    prior = load_heads(read(FORMER))
    table = lookup()
    for r, item, v in population()["dev"]:
        lead = before(r.text)
        lang = script(lead)
        scores = {m: h.score(signals(lead, item), v, "free")["score"] for m, h in heads.items()}
        scope = not inspect_scope(r.message, item)["hold"]
        g = {m: prior[m].score(lead, item, v) for m in ("joint", "vector")}
        paths = []
        for lex in (table, {}):
            z = evidence(lead, item, lex)
            c = z["channel"]
            yes = scope and not z["hold"] and support(g, c)
            paths.append((c, yes))
        yield r, lang, scores, paths


def calibrate(data, variant, mode):
    separate = variant != "pooled"
    positions = STRATA if separate else ("pooled",)
    rows = []
    for r, s, d, paths in data:
        c, yes = paths[int(variant == "without_table")]
        rows.append((r, s, d[mode], c if separate else "pooled", yes))
    limits = {}
    cuts = {}
    for name in positions:
        limits[name] = max(
            (z for r, _, z, c, yes in rows if not r.gold and c == name and yes), default=None
        )
        floor = 0 if name == "covered" else 0.12
        h = limits[name]
        cuts[name] = max(float(floor), round(h + 0.03, 7) if h is not None else 0.0)

    def stats(part):
        seen = Counter()
        for r, _s, z, c, yes in part:
            seen["pos" if r.gold else "neg"] += 1
            if yes and z >= cuts[c]:
                seen["keep" if r.gold else "wrong"] += 1
        return {k: seen[k] for k in ("pos", "neg", "keep", "wrong")}

    return dict(
        cut=cuts,
        limits=limits,
        screened=stats(rows),
        raw=dict(wrong=sum(not r.gold and z >= 0 for r, s, z, c, yes in rows)),
        channels={k: stats(x for x in rows if x[3] == k) for k in (*positions, "free")},
        by_language={k: stats(x for x in rows if x[1] == k) for k in SLICES},
        by_kind={
            k: stats(x for x in rows if x[0].kind == k) for k in sorted({x[0].kind for x in rows})
        },
    )


def fit():
    data = list(cases())
    require(len(data) == 1752, "development coverage")
    board = {
        v: {m: calibrate(data, v, m) for m in MODES} for v in ("full", "without_table", "pooled")
    }
    return dict(
        schema=SCHEMA, model=sha(MODEL), table=sha(TABLE), board=board, selected=pick(board["full"])
    )


def settings(path=GATE):
    doc = read(path)
    require(
        doc["schema"] == SCHEMA
        and doc["model"] == sha(MODEL)
        and doc["table"] == sha(TABLE)
        and doc["selected"] == pick(doc["board"]["full"]),
        "unverified gate",
    )
    require(
        all(
            type(z) is float and 0.0 <= z <= 100
            for b in doc["board"].values()
            for row in b.values()
            for z in row["cut"].values()
        ),
        "invalid thresholds",
    )
    return doc


def verify(path=GATE, *, write=False):
    result = fit()
    if write and not path.exists():
        save(path, result)
    require(digest(result) == digest(settings(path)), "different calibration")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=GATE)
    a = p.parse_args()
    result = verify(a.path, write=a.fit)
    print(result["selected"])
    for v, board in result["board"].items():
        for k, row in board.items():
            print(v, k, row["cut"], row["screened"])
