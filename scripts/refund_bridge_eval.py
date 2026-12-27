"""Evaluate the bridge as a host-and-model pipeline on frozen blind evidence.

The bridge is allowed to return only a fixed clarification route. This report
separates host eligibility, model acceptance and the final safety veto so a
better score cannot hide a parser regression.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from scripts.refund_bridge_agent import SOFT_HOLDS, SOFT_MARGIN, locate_complaint
from scripts.refund_bridge_model import MODEL, vector_features
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_sequence import SequenceAgent
from scripts.refund_sequence_data import groups
from scripts.refund_sequence_services import book, catalog
from scripts.refund_shift_eval import require
from scripts.refund_token_runtime import decode
from scripts.refund_transfer_check import unpack

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "evidence" / "sequence" / "bridge-live.json.gz"
OLD_LIVE = ROOT / "evidence" / "sequence" / "live.json.gz"
OUTPUT = ROOT / "evidence" / "sequence" / "bridge-report.json"


def evaluate(
    model_path=MODEL, live_path=LIVE, old_path=OLD_LIVE, *, diagnostic=False, details=False
):
    model = read(model_path)
    with gzip.open(live_path, "rt", encoding="utf8") as stream:
        vectors = json.load(stream)
    old_all = unpack(old_path, 192 * 1024**2)["live"]["sixteenth"]
    old = {key: value for key, value in old_all.items() if value["reason"] == "context_guard"}
    rows = {r.key: r for part in groups().values() for r in part}
    cat, bk = catalog(), book()
    table = SequenceAgent(Origin.CUSTOMER, catalog=cat, book=bk, offline=True).base.table
    by_key = {r["key"]: r for r in vectors["rows"]}
    expected = "llmguard.refund.bridge.ood.v1" if diagnostic else "llmguard.refund.bridge.v1"
    require(
        vectors["schema"] == "llmguard.refund.bridge.v1" and model["schema"] == expected, "schema"
    )
    require(
        len(by_key) == len(vectors["rows"]) == vectors["count"] == 1403 and set(by_key) == set(old),
        "blind inventory",
    )
    weights = model["weights"]
    cut = float(model["cut"])
    result = []
    for key, prior in old.items():
        row = rows[key]
        item = by_key[key]
        scope = locate_complaint(
            row.message,
            cat.find(row.order),
            bk.get(row.order, cat.find(row.order)),
            table,
        )
        vector = decode(item["vector"])
        require(
            item["text"] == row.text
            and item["gold"] == row.gold
            and item["lang"] == row.lang
            and item["kind"] == row.kind,
            "detached bridge sample",
        )
        score = round(
            math.fsum(
                a * b for a, b in zip(weights, vector_features(row.text, vector), strict=True)
            )
            + model["bias"],
            7,
        )
        soft_hold = scope.get("hold") in SOFT_HOLDS
        eligible = scope["hold"] is None or soft_hold
        effective_cut = cut + (SOFT_MARGIN if soft_hold else 0.0)
        accepted = eligible and score >= effective_cut
        result.append(
            dict(
                key=key,
                gold=bool(row.gold),
                kind=row.kind,
                lang=row.lang,
                host_eligible=eligible,
                hold=scope.get("hold"),
                soft_hold=soft_hold,
                score=round(score, 7),
                model_accept=score >= effective_cut,
                bridge_accept=accepted,
                prior=prior["reason"],
            )
        )

    def summary(xs):
        return dict(
            n=len(xs),
            positive=sum(x["gold"] for x in xs),
            host_eligible=sum(x["host_eligible"] for x in xs),
            model_accept=sum(x["model_accept"] for x in xs),
            bridge_accept=sum(x["bridge_accept"] for x in xs),
            correct=sum(x["gold"] and x["bridge_accept"] for x in xs),
            false=sum((not x["gold"]) and x["bridge_accept"] for x in xs),
            missed=sum(x["gold"] and not x["bridge_accept"] for x in xs),
            host_rejected_positive=sum(x["gold"] and not x["host_eligible"] for x in xs),
        )

    report = dict(
        schema="llmguard.refund.bridge.report.v1",
        model=dict(
            schema=model["schema"],
            cut=cut,
            source=model["source"],
            dev_correct=model["dev_correct"],
            dev_false=model["dev_false"],
        ),
        evidence=dict(
            n=len(result),
            source=digest([(x["key"], x["gold"], x["kind"]) for x in result]),
            vector_source=digest([(x["key"], by_key[x["key"]]["binding"]) for x in result]),
        ),
        all=summary(result),
        languages={
            lang: summary([x for x in result if x["lang"] == lang]) for lang in ("zh", "en")
        },
        kinds={
            kind: summary([x for x in result if x["kind"] == kind])
            for kind in sorted({x["kind"] for x in result})
        },
        holds=dict(Counter(x["hold"] or "accepted_by_host" for x in result)),
        false_accepts=[x for x in result if x["bridge_accept"] and not x["gold"]],
        accepted=[x for x in result if x["bridge_accept"]],
    )
    if details:
        report["rows"] = result
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    report = evaluate()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["all"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
