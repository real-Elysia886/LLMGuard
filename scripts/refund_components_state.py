"""Condition an aligned Q8 readout on the predicate following the bound component."""

from __future__ import annotations

import argparse
import base64
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts import refund_components_polarity as polarity
from scripts import refund_components_source as first
from scripts.qwen_base import sha
from scripts.refund_components_fit import LANGS, MODES, REG, select
from scripts.refund_components_gate import MARGIN, MINIMUM, predicate
from scripts.refund_components_source import FOLDER, vectors
from scripts.refund_contrast_lexicon import TABLE, lookup
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_span_features import local, support
from scripts.refund_span_fit import BANDS, LEX, Probe
from scripts.refund_span_rules import partition
from scripts.refund_transfer_data import save

MODEL = FOLDER / "state.json"
SCHEMA = "llmguard.components.state.v1"
# Shared cues for both languages. Surface negation is ambiguous without its complement.
CUES = tuple(
    re.compile(pattern)
    for pattern in (
        r"不|无|没|未|\b(?:no|not|never|without|[a-z]+n't)\b",
        r"已经|终于|刚才|现在|一直是|本来|如今|一直很|现在很|总算|恢复|还是很|\b(?:now|finally|back to|again|already|still|always|again|recovered|recently|since)\b",
        r"并没|并不|一点|毫无|根本没|从来|从不|也不|从未|根本不|\b(?:never|at all|no longer|actually|in fact|not even)\b",
        r"太|特别|有些|有点|非常|厉害|极了|很多|全是|过于|越来越|得很|总是|\b(?:too|badly|far|extremely|gets?|a lot|keeps?|always|every|all over|completely)\b",
        r"失去|无法|不能|没法|不了|不[上中出动牢住开稳紧起进成回准好严亮对着清]|不到|不起来|不下|\b(?:cannot|can't|won't|wouldn't|couldn't|doesn't|fails?|unable|will not|does not|did not)\b",
        r"一.{1,5}就|每.{1,4}就|才.{1,6}就|总在|经常|反复|时不时|\b(?:whenever|every|after|before|within|soon|constantly|sometimes|keep|keeps)\b",
        r"(?:没(?:有)?|不|无|未)(?:再|怎么|任何|发生|出现|什么|那么|太|过|那么|会)?(?:[偏漏碎伤破脏硬烂错黄卡吵湿冷短长紧弱重断弯霉歪裂坏差掉松疼酸干翘暗]|损坏|受损|发霉|脱落|变形|变色|粘连|噪音|问题|故障)|\b(?:no|not|never|isn't|aren't|doesn't|wasn't|without|didn't|hasn't)(?: too| that| any| very| badly| really| as)? (?:leak\w*|fault\w*|fail\w*|broken|loose|crack\w*|snapped|weak|bent|broke|worn|damag\w*|dirty|noisy|hard|damp|tight|crooked|torn|dry|fallen|stuck|wrong|scratch\w*|issues?|problem\w*|small|large|short|long|slip\w*|stain\w*)\b",
        r"不(?:能|够)?(?:清楚|正常|工作|启动|准确|使用|稳定|平整|平衡|灵活|合适|固定|可用|牢固|结实|一致|对称|清晰|均匀|顺畅)|没(?:有)?(?:装|贴|封|拧|做好|洗|缝|对齐|作用|好|反应|声音|显示|信号)|\b(?:not|no|won't|doesn't|isn't|can't|without|aren't)(?: properly| firmly)? (?:work\w*|function\w*|clear|readable|secure|flat|clean|accurate|installed|play\w*|respond\w*|operate|fit\w*|mov\w*|light|shut|close|connect|open|attached|seal\w*|turn\w*|hold|response|sound|power|stable|dry|tighten|support|run|wind|stick|straight|stay|locked|even)\b",
        r"一直很|完好|恢复|正常|平稳|结实|牢固|完美|良好|满意|健康|顺畅|完整|修好|弄好|没事|全好|没问题|一样长|还好|\b(?:fixed|intact|well|perfect\w*|working|great|fine|stable|fit|smooth\w*|secure\w*|healthy|strong|properly|repaired|mended|resolved|easily|correct|flawless\w*|satisfied)\b",
        r"弯|歪|破|坏|裂|松|掉|湿|漏|脱|疼|卡|错|脏|发霉|粘|停|糊|歪|掉|缺|抖|偏|卷|短|酸|吵|断|弱|空|翘|不对|模糊|脱落|缝隙|异响|划痕|变形|\b(?:leak\w*|broke\w*|fault\w*|fail\w*|crooked|swollen|uneven|loose|crack\w*|slip\w*|snapped|weak|bent|worn|bad|damag\w*|dirty|noisy|hard|damp|tight|torn|fallen|stuck|wrong|scratch\w*|issue\w*|problem\w*|peel\w*|smudged|blurry|stain\w*|jam\w*|missing|split|fell|cut|empty|short|long|small|large)\b",
    )
)
NEGATIVE = re.compile(r"没|不|无|未|\b(?:no|not|never|[a-z]+n't|without)\b")


def features(tail, table):
    flags = [int(bool(p.search(tail))) for p in CUES]
    neg = int(bool(NEGATIVE.search(tail)))
    # Replace the previous position statistics with predicate cues and interactions.
    return (*local(tail, table)[:-20], *flags, *(neg * x for x in flags))


def dataset():
    table = lookup()
    rows: dict[str, list[tuple[first.Case, tuple, tuple, str | None]]] = {"train": [], "dev": []}
    for m in (first, polarity):
        sets = vectors(m.VECTORS, m.samples)
        tags = {r.key: (subject, tail) for _, r, _, subject, tail in m.pieces()}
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
                        else support(f, table) or predicate(tail, r.lang, table)
                    )
                rows[split].append((r, features(tail, table), v, why))
    return rows, dict(
        first=sha(first.VECTORS),
        polarity=sha(polarity.VECTORS),
        table=sha(TABLE),
        samples=digest([(r.key, x, why) for part in rows.values() for r, x, _, why in part]),
    )


def calibrate(k, obj, dev):
    head = Probe(k, obj)
    data = [(r, why, head.score(x, v, r.lang)["score"]) for r, x, v, why in dev]
    board = {}
    cuts = dict.fromkeys(BANDS, 0.0)
    for lang in LANGS:
        group = [(r, why, z) for r, why, z in data if r.lang == lang]
        # The sentence-only arm has no subject check or predicate evidence.
        kept = [(r, z) for r, why, z in group if not why or k == "sentence"]
        worst = max(z for r, z in kept if not r.gold)
        cuts[lang] = cut = max(MINIMUM, round(worst + MARGIN, 7))
        require(
            math.isfinite(cut) and sum(not r.gold for r, z in kept) >= 20, "insufficient controls"
        )
        passed = [r for r, z in kept if z >= cut]
        board[lang] = dict(
            n=len(group),
            kept=len(kept),
            kept_positive=sum(r.gold for r, z in kept),
            retained=dict(Counter(r.kind for r, z in kept)),
            correct=sum(r.gold for r in passed),
            error=sum(not r.gold for r in passed),
            services=len({r.order[3:] for r in passed if r.gold}),
            worst=worst,
            ids=[r.key for r, z in kept if not r.gold and z == worst],
            raw=dict(Counter(r.kind for r, z in kept if z >= 0)),
        )
    return dict(cuts=cuts, language=board, scores={r.key: z for r, _, z in data})


def fit():
    limit_threads()
    import numpy as np

    rows, meta = dataset()
    m = len(rows["train"])
    mat = np.empty((m, 1191), dtype=np.float64)
    y = np.empty(m, dtype=np.float64)
    weights = np.empty(m, dtype=np.float64)
    groups = defaultdict(list)
    for i, (r, x, v, _) in enumerate(rows["train"]):
        mat[i, :1024] = v
        mat[i, 1024:] = x
        y[i] = 1.0 if r.gold else -1.0
        weights[i] = (6 if r.gold else 1) if r.order.startswith("P") else 3
        groups[r.group].append(i)
    require(
        len(groups) == 384 and all((weights[ix] @ y[ix]) == 0 for ix in groups.values()),
        "unbalanced group",
    )
    models = {}
    board = {}
    for k in MODES:
        check_memory()
        x = mat.copy()
        t = y.copy()
        if k == "paired":
            for ix in groups.values():
                x[ix] += mat[ix] - mat[ix].mean(0)
                t[ix] += y[ix] - y[ix].mean()
        if k == "local":
            x[:, :1024] = 0
        if k == "sentence":
            x[:, 1024:] = 0
        x[:, 1024:] *= 0.09
        center = np.average(x, axis=0, weights=weights)
        offset = np.average(t, weights=weights)
        x -= center
        gram = (x.T * weights) @ x
        gram.flat[:: len(gram) + 1] += REG
        w = np.linalg.solve(gram, x.T @ (weights * (t - offset)))
        b = round(float(offset - center @ w), 11)
        w[1024:] *= 0.09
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
    )


def load(obj):
    require(
        obj["schema"] == SCHEMA
        and set(obj["heads"]) == set(obj["board"]) == set(MODES)
        and obj["selected"] == select(obj["board"])
        and all(obj["heads"][k]["cuts"] == obj["board"][k]["cuts"] for k in MODES),
        "invalid state model",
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
        "changed state gate",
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
    print(doc["selected"], sha(a.path))
    for k, d in doc["board"].items():
        print(
            k,
            d["cuts"],
            {
                lang: (x["correct"], x["kept_positive"], x["error"], x["ids"])
                for lang, x in d["language"].items()
            },
        )
