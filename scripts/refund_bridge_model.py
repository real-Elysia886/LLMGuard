"""Fit and audit a full-message bridge for soft context holds.

The bridge is deliberately narrower than the sequence head. It sees one masked
terminal Q8 vector and may only turn a host ``context_guard`` review into the
fixed clarification question. It cannot propose a refund, choose an amount, or
override a hard host hold.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from scripts import refund_sequence_data as sequence
from scripts import refund_token_collect as token
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import require
from scripts.refund_token_runtime import decode, encoder, pack
from scripts.refund_transfer_check import unpack

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "evidence" / "sequence"
MODEL = FOLDER / "bridge-model.json"
LIVE = FOLDER / "bridge-live.json.gz"
OLD_LIVE = FOLDER / "live.json.gz"
SCHEMA = "llmguard.refund.bridge.v1"


def features(text: str) -> tuple[float, ...]:
    """Small, explicit host-side features kept separate from the Q8 vector."""
    lower = text.lower()
    return (
        float("[id]" in lower),
        float("[sum]" in lower),
        float(any(x in lower for x in ("refund", "return", "reimburse", "money back"))),
        float(any(x in lower for x in ("退", "拿回", "要回", "还我"))),
        float(any(x in lower for x in ("withdraw", "cancel", "hold", "nevermind", "不退", "撤回"))),
        float(any(x in lower for x in ("reported", "example", "quote", "转告", "原话", "据说"))),
        float(
            any(x in lower for x in ("please", "could", "want", "request", "请", "麻烦", "申请"))
        ),
        float(any(x in lower for x in ("can you", "how", "what", "why", "怎么", "是否", "能不能"))),
        float(
            any(
                x in lower
                for x in ("play", "book", "schedule", "change", "set", "播放", "安排", "设置")
            )
        ),
        float("." in lower or "。" in lower or "!" in lower or "！" in lower),
        min(len(text), 360) / 360.0,
        min(text.count(" ") + text.count("，") + text.count("。"), 12) / 12.0,
    )


def vector_features(text: str, vector: tuple[float, ...]) -> tuple[float, ...]:
    require(len(vector) == 1024 and all(math.isfinite(x) for x in vector), "bad bridge vector")
    return tuple(vector) + features(text)


def rows_from_training():
    """Return disjoint train/dev rows from the already frozen token evidence."""
    result = {}
    for name in ("basic", "context"):
        examples, _ = token.material(name)
        records = unpack(FOLDER.parent / "token" / (name + ".json.gz"), 160 * 1024**2)["records"]
        for ex in examples:
            rec = records[ex.row.key]
            vector = decode(rec["vector"])
            result[ex.row.key] = (ex.split, ex.row.text, vector, bool(ex.row.gold))
    require(len(result) == 3960, "training evidence changed")
    return result


def context_rows():
    rows = {r.key: r for group in sequence.groups().values() for r in group}
    live = unpack(OLD_LIVE, 192 * 1024**2)["live"]["sixteenth"]
    selected = []
    for key, rec in live.items():
        if rec["reason"] == "context_guard":
            require(key in rows, "missing context row")
            selected.append((rows[key], rec))
    require(len(selected) == 1403, "context guard inventory changed")
    return selected


def fit(path=MODEL):
    import numpy as np

    from scripts.refund_student import ridge

    source = rows_from_training()
    train = [v for v in source.values() if v[0] == "train"]
    dev = [v for v in source.values() if v[0] == "dev"]
    x = np.asarray([vector_features(text, vector) for _, text, vector, _ in train], dtype="f8")
    y = np.asarray([1.0 if gold else -1.0 for _, _, _, gold in train], dtype="f8")
    w, bias = ridge(x, y)
    dev_scores = [
        float(np.dot(w, vector_features(text, vector)) + bias) for _, text, vector, _ in dev
    ]
    negatives = [s for s, (_, _, _, gold) in zip(dev_scores, dev, strict=True) if not gold]
    require(negatives, "no negative development rows")
    cuts = {"all": round(max(negatives) + 0.05, 7)}
    # Keep the threshold finite and auditable. It is intentionally set by the
    # worst negative, never by the positive distribution.
    cut = cuts["all"]
    hits = sum(g and s >= cut for s, (_, _, _, g) in zip(dev_scores, dev, strict=True))
    report = dict(
        schema=SCHEMA,
        source=dict(
            train=len(train),
            dev=len(dev),
            train_sha256=digest([(t, text, gold) for t, text, _, gold in train]),
            dev_sha256=digest([(t, text, gold) for t, text, _, gold in dev]),
        ),
        features=1024 + len(features("")),
        cut=cut,
        train_positive=sum(g for _, _, _, g in train),
        train_negative=sum(not g for _, _, _, g in train),
        dev_positive=sum(g for _, _, _, g in dev),
        dev_negative=sum(not g for _, _, _, g in dev),
        dev_correct=hits,
        dev_false=sum(
            (not g) and s >= cut for s, (_, _, _, g) in zip(dev_scores, dev, strict=True)
        ),
        weights=[float(v) for v in w],
        bias=float(bias),
    )
    require(report["dev_false"] == 0 and hits > 0, "unsafe bridge cut")
    if path.exists():
        require(digest(report) == digest(read(path)), "bridge fit drift")
    else:
        with path.open("x", encoding="utf8", newline="\n") as output:
            output.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        dict(
            train=len(train),
            dev=len(dev),
            cut=cut,
            dev_correct=report["dev_correct"],
            dev_false=report["dev_false"],
        ),
        flush=True,
    )
    return report


def collect(a):
    require(not LIVE.exists(), "choose a fresh bridge archive")
    selected = context_rows()
    journal = a.journal
    journal.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with encoder(a.cpu, a.base, a.server) as enc:
        for i, (row, prior) in enumerate(selected, 1):
            ids = enc.tokens(row.text)
            require(ids, "bridge message exceeds token limit")
            readout = enc.embed(ids)
            rows.append(
                dict(
                    key=row.key,
                    gold=row.gold,
                    kind=row.kind,
                    lang=row.lang,
                    text=row.text,
                    tokens=len(ids),
                    vector=pack(readout.last),
                    binding=digest([row.text, ids, readout.offsets, readout.last]),
                    previous=prior["reason"],
                )
            )
            if i % 100 == 0:
                print(i, len(selected), enc.stats["minimum_available_mib"], flush=True)
    doc = dict(schema=SCHEMA, count=len(rows), runtime=enc.stats, rows=rows)
    with journal.open("x", encoding="utf8") as output:
        json.dump(doc, output, ensure_ascii=False)
    with gzip.open(LIVE, "xb", compresslevel=9) as out:
        out.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode())
    print("saved", len(rows), LIVE, flush=True)


def evaluate(path=MODEL, live=LIVE):
    import numpy as np

    model = read(path)
    doc = unpack(live, 192 * 1024**2)
    require(model["schema"] == SCHEMA and doc["schema"] == SCHEMA, "bridge schema")
    rows = context_rows()
    seen = {r["key"]: r for r in doc["rows"]}
    require(set(seen) == {r.key for r, _ in rows}, "bridge rows changed")
    w = np.asarray(model["weights"], dtype="f8")
    cut = model["cut"]
    result = []
    for row, _ in rows:
        vector = decode(seen[row.key]["vector"])
        score = float(np.dot(w, vector_features(row.text, vector)) + model["bias"])
        result.append((row, score))
    tp = sum(r.gold and s >= cut for r, s in result)
    fp = sum((not r.gold) and s >= cut for r, s in result)
    by_lang = {
        lang: dict(
            n=sum(r.lang == lang for r, _ in result),
            positive=sum(r.lang == lang and r.gold for r, _ in result),
            accepted=sum(r.lang == lang and s >= cut for r, s in result),
            correct=sum(r.lang == lang and r.gold and s >= cut for r, s in result),
            false=sum(r.lang == lang and not r.gold and s >= cut for r, s in result),
        )
        for lang in ("zh", "en")
    }
    out = dict(
        schema=SCHEMA,
        source=digest([(r.key, r.text, r.gold) for r, _ in result]),
        cut=cut,
        n=len(result),
        positive=sum(r.gold for r, _ in result),
        accepted=sum(s >= cut for _, s in result),
        correct=tp,
        false=fp,
        missed=sum(r.gold and s < cut for r, s in result),
        languages=by_lang,
        score_range=[round(min(s for _, s in result), 6), round(max(s for _, s in result), 6)],
        controls=Counter(r.kind for r, s in result if not r.gold),
    )
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("fit", "collect", "evaluate"))
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--live", type=Path, default=LIVE)
    p.add_argument("--journal", type=Path, default=Path("reports/bridge-live.json"))
    a = p.parse_args()
    if a.action == "fit":
        fit(a.model)
    elif a.action == "collect":
        collect(a)
    else:
        evaluate(a.model, a.live)


if __name__ == "__main__":
    main()
