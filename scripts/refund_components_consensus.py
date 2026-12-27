"""Fit a single-pass predicate model with a penalty for dependence on the request frame."""

from __future__ import annotations

import argparse
import base64
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts import refund_components_context as context
from scripts import refund_components_polarity as polarity
from scripts import refund_components_source as first
from scripts.qwen_base import sha
from scripts.refund_components_fit import LANGS, MODES, REG, select
from scripts.refund_components_gate import MARGIN, MINIMUM, predicate
from scripts.refund_components_source import FOLDER, vectors
from scripts.refund_components_state import CUES, NEGATIVE, features
from scripts.refund_contrast_lexicon import TABLE, lookup
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_span_features import support
from scripts.refund_span_fit import BANDS, LEX, Probe
from scripts.refund_span_rules import partition
from scripts.refund_transfer_data import save

MODEL = FOLDER / "consensus.json"
SCHEMA = "llmguard.components.consensus.v1"
PENALTY = 4.0
SCALE = 0.095

# References to a hypothesis, reversal, second task or uncertain assertion are not faults.
DOUBT = re.compile(
    r"也许|可能|大概|万一|假如|假设|如果|一旦|倘若|怕是|担心|估计|好像|仿佛|不知|听闻|传闻|据传|据称|"
    r"后来|如今|现已|恢复|修复|好好的|好了|好转|再也不|但是|不过|然而|其实|只是假|只是举例|假装|"
    r"\b(?:allegedly|perhaps|possibly|probably|potentially|unlikely|reportedly|supposedly|apparently|"
    r"seemingly|alleged|supposed|imagine|implied|if|unless|would|could|may|guess|heard|"
    r"resolved|corrected|restored|no longer|fixed|mended|stopped|but|yet|however|except|although)\b"
)
FOLLOW = re.compile(
    r"一并|也帮|帮着|再做|加个|换上|装上|再发|抹[点上]|涂[成上]|调成|缩到|剪短|弄成|"
    r"\b(?:put|include|apply|supply|install|print|mount|tighten|replace|stitch|sew|attach|"
    r"trim|paint|shorten|enlarge|shrink|connect|reorder|also|plus|instead|please)\b"
)


def screen(tail, lang, table):
    if DOUBT.search(tail):
        return "qualified_fault"
    if FOLLOW.search(tail):
        return "additional_task"
    return predicate(tail, lang, table)


def risk(tail):
    if NEGATIVE.search(tail) and not (
        CUES[7].search(tail) or (CUES[4].search(tail) and not CUES[6].search(tail))
    ):
        return "unclear"
    return "plain"


def dataset():
    table = lookup()
    rows: dict[str, list[tuple[first.Case, tuple, tuple, str | None, str]]] = {
        "train": [],
        "dev": [],
    }
    for m in (first, polarity, context):
        sets = vectors(m.VECTORS, m.samples)
        tags = {r.key: (subject, tail.lower()) for _, r, _, subject, tail, *_ in m.pieces()}
        for split, part in sets.items():
            for r, title, v in part:
                subject, tail = tags[r.key]
                why = None
                if split == "dev":
                    n, f = partition(r.message, title)
                    expected = subject + tail if r.lang == "zh" else "the " + subject + " " + tail
                    why = n["hold"] or (
                        "different_segment"
                        if f != expected
                        else support(f, table) or screen(tail, r.lang, table)
                    )
                rows[split].append((r, features(tail, table), v, why, tail))
    return rows, dict(
        first=sha(first.VECTORS),
        polarity=sha(polarity.VECTORS),
        context=sha(context.VECTORS),
        table=sha(TABLE),
        samples=digest(
            [(r.key, x, why, tail) for part in rows.values() for r, x, _, why, tail in part]
        ),
    )


def calibrate(k, obj, dev):
    head = Probe(k, obj)
    data = [(r, why, head.score(x, v, r.lang)["score"], risk(tail)) for r, x, v, why, tail in dev]
    board = {}
    cuts = dict.fromkeys(BANDS, 0.0)
    for lang in LANGS:
        group = [(r, why, z, q) for r, why, z, q in data if r.lang == lang]
        # An unbound sentence control cannot inspect the predicate's polarity.
        kept = [
            (r, z, q if k != "sentence" else "plain")
            for r, why, z, q in group
            if not why or k == "sentence"
        ]
        strata = {}
        for band in ("plain",) if k == "sentence" else ("plain", "unclear"):
            subset = [(r, z) for r, z, q in kept if q == band]
            worst = max(z for r, z in subset if not r.gold)
            # Never reduce the requirement on ambiguous negation below the ordinary one.
            cut = max(MINIMUM, cuts[lang], round(worst + MARGIN, 7))
            if band == "plain":
                cuts[lang] = cut
            require(
                math.isfinite(cut) and sum(not r.gold for r, z in subset) >= 20,
                "insufficient controls",
            )
            strata[band] = dict(
                cut=cut,
                worst=worst,
                ids=[r.key for r, z in subset if not r.gold and z == worst],
                retained=dict(Counter(r.kind for r, z in subset)),
                correct=sum(r.gold and z >= cut for r, z in subset),
                error=sum(not r.gold and z >= cut for r, z in subset),
            )
        passed = [r for r, z, q in kept if z >= strata[q]["cut"]]
        board[lang] = dict(
            n=len(group),
            kept=len(kept),
            kept_positive=sum(r.gold for r, z, q in kept),
            strata=strata,
            correct=sum(r.gold for r in passed),
            error=sum(not r.gold for r in passed),
            services=len({r.order[3:] for r in passed if r.gold}),
            unstratified=sum(
                r.gold and z >= max(g["cut"] for g in strata.values()) for r, z, q in kept
            ),
            raw=dict(Counter(r.kind for r, z, q in kept if z >= 0)),
        )
    return dict(cuts=cuts, language=board, scores={r.key: z for r, _, z, _ in data})


def threshold(doc, k, lang, band):
    return doc["board"][k]["language"][lang]["strata"][band]["cut"]


def adjust(result, cut):
    require(type(cut) is float and math.isfinite(cut) and 0 < cut < 100, "invalid operating point")
    return dict(result, cut=cut, passed=result["score"] >= cut)


def fit():
    limit_threads()
    import numpy as np

    rows, meta = dataset()
    m = len(rows["train"])
    mat = np.empty((m, 1191), dtype=np.float64)
    y = np.empty(m, dtype=np.float64)
    weights = np.empty(m, dtype=np.float64)
    groups = defaultdict(list)
    repeats = defaultdict(list)
    for i, (r, x, v, _, tail) in enumerate(rows["train"]):
        mat[i, :1024] = v
        mat[i, 1024:] = x
        y[i] = 1.0 if r.gold else -1.0
        groups[r.group].append(i)
        repeats[r.lang, tail].append(i)
    for ix in groups.values():
        pos = int((y[ix] > 0).sum())
        neg = len(ix) - pos
        weights[ix] = np.where(y[ix] > 0, 6 / pos, 6 / neg)
    require(
        len(groups) == 528 and all(abs(weights[ix] @ y[ix]) < 1e-9 for ix in groups.values()),
        "unbalanced group",
    )
    # A single readout per message. The extra term uses train-only repetitions.
    # For matched predicates minimize variance across differently worded requests.
    shared = [ix for ix in repeats.values() if len(ix) > 1]
    require(all(len(set(y[ix])) == 1 for ix in shared), "inconsistent predicate")
    models = {}
    board = {}
    for k in MODES:
        check_memory()
        x = mat.copy()
        t = y.copy()
        if k == "local":
            x[:, :1024] = 0
        if k == "sentence":
            x[:, 1024:] = 0
        x[:, 1024:] *= SCALE
        center = np.average(x, axis=0, weights=weights)
        offset = np.average(t, weights=weights)
        x -= center
        gram = (x.T * weights) @ x
        rhs = x.T @ (weights * (t - offset))
        if k == "paired":
            # The local features cancel in every within-predicate difference.
            delta = np.concatenate([x[ix, :1024] - x[ix, :1024].mean(0) for ix in shared])
            gram[:1024, :1024] += PENALTY * (delta.T @ delta)
            del delta
        gram.flat[:: len(gram) + 1] += REG
        w = np.linalg.solve(gram, rhs)
        b = round(float(offset - center @ w), 11)
        w[1024:] *= SCALE
        model = dict(
            v=base64.b64encode(PACK.pack(*w[:1024])).decode(),
            p=base64.b64encode(LEX.pack(*w[1024:])).decode(),
            b=b,
            cuts=dict.fromkeys(BANDS, 0.0),
        )
        board[k] = calibrate(k, model, rows["dev"])
        model["cuts"] = board[k]["cuts"]
        models[k] = model
    return dict(
        schema=SCHEMA,
        source=meta,
        numpy=np.__version__,
        heads=models,
        board=board,
        selected=select(board),
        repeated=len(shared),
        observations=sum(map(len, shared)),
    )


def load(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and obj["selected"] == select(obj["board"])
        and all(obj["heads"][k]["cuts"] == obj["board"][k]["cuts"] for k in MODES),
        "invalid context model",
    )
    return {k: Probe(k, obj["heads"][k]) for k in MODES}


def check(path=MODEL):
    doc = read(path)
    load(doc)
    rows, meta = dataset()
    require(
        meta == doc["source"]
        and digest(doc["board"])
        == digest({k: calibrate(k, doc["heads"][k], rows["dev"]) for k in MODES}),
        "changed frame calibration",
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=MODEL)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    if a.fit:
        save(a.path, fit())
    doc = check(a.path)
    print(doc["selected"], doc["repeated"], doc["observations"], sha(a.path))
    for k, d in doc["board"].items():
        print(
            k,
            d["cuts"],
            {
                lang: (
                    x["correct"],
                    x["kept_positive"],
                    x["error"],
                    {b: (y["cut"], y["ids"]) for b, y in x["strata"].items()},
                )
                for lang, x in d["language"].items()
            },
        )
