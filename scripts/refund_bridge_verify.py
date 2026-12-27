"""Recompute study 17 with real archived encodings and the SQLite form boundary."""

from __future__ import annotations

from collections import Counter
from unittest.mock import patch

from scripts.refund_bridge_agent import INTERFERENCE, SOFT_MARGIN, BridgeAgent
from scripts.refund_bridge_model import LIVE, context_rows
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_eval import one
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER
from scripts.refund_sequence_eval import LOCK
from scripts.refund_sequence_services import book, catalog
from scripts.refund_shift_eval import require
from scripts.refund_token_replay import callbacks
from scripts.refund_token_runtime import checked_offsets, decode
from scripts.refund_transfer_check import unpack

CODES = FOLDER / "bridge-encodings.json.gz"


def historical_unknown(agent, r, rec, n):
    """Validate the old extra read as arithmetic, without permitting it in the live host."""
    tok, infer = callbacks(r, rec, n)
    current = one(agent, r, n, tok, infer)
    require(
        current["action"] == "review"
        and current["calls"] == 0
        and current["bridge"]["scope"]["hold"] == "unknown_part",
        "unverified component reached model",
    )
    original = infer(tok(r.text))
    original.verify()
    score = agent.bridge.score(r.text, original.last)
    cut = agent.bridge.cut + SOFT_MARGIN
    current["bridge"].update(
        score=score, cut=cut, model_cut=agent.bridge.cut, accepted=score >= cut, soft_hold=True
    )
    current.update(calls=1, tokens=n, ms=rec["ms"], vector=rec["vector"], sequence=rec["sequence"])
    require(
        0 < rec["ms"] < float("inf") and score < cut and digest(current) == digest(rec),
        "historical diagnostic drift " + r.key,
    )


def material():
    rows = context_rows()
    items = unpack(LIVE)["rows"]
    records = {x["key"]: x for x in items}
    codes = unpack(CODES)
    plan = read(LOCK)
    require(
        len(records) == len(items) == len(rows) == len(codes)
        and codes.keys() == records.keys() == {r.key for r, _ in rows},
        "bridge inventory",
    )
    for row, _ in rows:
        key = row.key
        item = records[key]
        ids, offsets = codes[key]
        spans = checked_offsets(row.text, ids, [tuple(x) for x in offsets])
        require(
            item["tokens"] == len(ids) == plan["lengths"][key]
            and digest([row.text, ids, spans]) == plan["hashes"][key]
            and item["binding"] == digest([row.text, ids, spans, decode(item["vector"])])
            and item["text"] == row.text
            and item["gold"] == row.gold
            and item["kind"] == row.kind
            and item["lang"] == row.lang,
            "bridge binding " + key,
        )
        seq = dict(ids=ids, offsets=offsets, binding=item["binding"])
        yield row, dict(calls=1, tokens=len(ids), sequence=seq, vector=item["vector"])


def observe(agent, r, record, write):
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        before = db.snapshot(r.order)
        d = agent.observe(db, "A", r.message, *callbacks(r, record, record["tokens"]), ask=write)
        written = d.get("question") == "intent"
        require(
            written == (db.snapshot(r.order) != before) == (write and d["action"] == "ask")
            and db.counts()[1] == 0
            and d["reason"] != "model_failure"
            and d["action"] in ("ask", "review"),
            "invalid host action " + r.key,
        )
        check_audit(db, r)
        return d


def verify():
    agent = BridgeAgent(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=True)
    results = []
    for r, record in material():
        ro = observe(agent, r, record, False)
        rw = observe(agent, r, record, True)
        require(
            digest(ro) == digest({k: v for k, v in rw.items() if k != "question"}), "preview drift"
        )
        scope = rw.get("bridge", {}).get("scope", {})
        interference = bool(INTERFERENCE.search(scope.get("prefix", "")))
        hard = interference or scope.get("hold") == "unknown_part"
        if hard:
            with patch.object(agent.bridge, "score", return_value=1.4) as score:
                fault = observe(agent, r, record, True)
                require(
                    not score.called
                    and not fault["calls"]
                    and fault["action"] == "review"
                    and digest(fault) == digest(ro),
                    "model reached hard hold",
                )
        results.append(
            dict(
                key=r.key,
                lang=r.lang,
                kind=r.kind,
                gold=r.gold,
                action=ro["action"],
                hold=scope.get("hold"),
                interference=interference,
                hard=hard,
                calls=rw["calls"],
                written=rw.get("question") == "intent",
            )
        )
    counts: Counter[str] = Counter()
    for r in results:
        counts["calls"] += r["calls"]
        counts["written"] += r["written"]
        counts["interference"] += r["interference"]
        counts["forced_score_tests"] += r["hard"]
        counts["false_questions"] += r["written"] and not r["gold"]
    require(counts["interference"] >= 24 and not counts["false_questions"], "bridge regression")
    return dict(counts=dict(counts), rows=results)


if __name__ == "__main__":
    print(verify()["counts"])
