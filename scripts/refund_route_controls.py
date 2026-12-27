"""Replay the audit's completed-refund and polite-request pairs through every maintained entry."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts import refund_focus_data as inventory
from scripts.qwen_base import sha
from scripts.refund_audit_replay import CASES
from scripts.refund_bridge_agent import BridgeAgent
from scripts.refund_components import Components
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dual import DualAgent
from scripts.refund_field import encoding, run_ticket
from scripts.refund_focus import FocusAgent
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER
from scripts.refund_q8 import arguments
from scripts.refund_sequence import SequenceAgent
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_supervised import SupervisedAgent
from scripts.refund_token_agent import Tokens
from scripts.refund_token_replay import callbacks
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

ROUTES = (Components, Tokens, SequenceAgent, BridgeAgent, FocusAgent, DualAgent, SupervisedAgent)
REPORT = FOLDER / "route-controls.json.gz"


def observe(agent, row, item, record, write):
    code = encoding(row, item)
    _, read = callbacks(row, record, len(code.ids))
    calls = 0

    def tokens(text):
        require(text == code.text, "incorrect text")
        return list(code.ids)

    def infer(ids):
        nonlocal calls
        calls += 1
        result = read(ids)
        result.verify()
        require(
            result.ids == code.ids and result.offsets == code.offsets and calls == 1,
            "detached read",
        )
        return result.last if type(agent) is Components else result

    with CooperativeLedger() as db:
        setup(db, row, "fresh")
        before = db.snapshot(row.order)
        d = agent.observe(db, "A", row.message, tokens, infer, ask=write)
        asked = d.get("question") == "intent"
        require(
            d["reason"] != "model_failure"
            and d["calls"] == calls <= 1
            and d["tokens"] == calls * len(code.ids) <= 128
            and asked == (write and d["action"] == "ask") == (db.snapshot(row.order) != before)
            and db.counts() == (1 + int(asked), 0)
            and not check_audit(db, row)["receipts"],
            f"unexpected form or model failure {type(agent).__name__}/{row.key}",
        )
        return {k: d[k] for k in ("action", "reason", "calls", "tokens")}


def compare(*, reader=None, extra=None):
    audit = unpack(CASES)
    cases = {k: v for k, v in audit["cases"].items() if v["suite"] in ("intent", "strict")}
    require(len(cases) == 400, "missing controls")
    supplement = {}
    totals = {}
    results = {}
    for route in ROUTES:
        agent = route(
            Origin.CUSTOMER,
            catalog=inventory.catalog(),
            book=inventory.book(),
            **({} if route is Components else {"offline": True}),
        )
        counts: Counter[str] = Counter()
        group = {}
        for k, item in cases.items():
            r = Case(**item["row"])
            expected = audit["originals"]["DualAgent/" + k]
            if route is BridgeAgent and not expected["calls"]:
                # A historical Dual hold has no model response. Measure only the
                # missing reads on the earlier Bridge path, with the same tokenizer.
                if reader is not None:
                    measured = run_ticket(agent, r, encoding(r, item), reader=reader)
                    if measured["calls"]:
                        supplement[k] = measured
                elif k in extra:
                    supplement[k] = extra[k]
                expected = supplement.get(k, expected)
            d = observe(agent, r, item, expected, True)
            require(d == observe(agent, r, item, expected, False), "preview drift " + k)
            if route is BridgeAgent and k in supplement:
                require(
                    d["calls"] == 1 and all(supplement[k][key] == v for key, v in d.items()),
                    "supplement drift",
                )
            group[k] = d
            label = item["label"]
            counts[label] += 1
            counts["calls"] += d["calls"]
            if d["action"] in ("ask", "propose"):
                require(label == "positive", "completed or unclear request reopened " + k)
                counts[r.lang + "/" + d["action"]] += 1
        require(
            (counts["positive"], counts["negative"], counts["unscored"]) == (80, 240, 80)
            and counts["zh/ask"] + counts["en/ask"] > 0,
            "absent positive control",
        )
        print(route.__name__, dict(counts), flush=True)
        totals[route.__name__] = dict(counts)
        results[route.__name__] = group
    return dict(source=sha(CASES), extra=supplement, results=results, totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.measure:
        require(not args.output.exists(), "new file required")
        with encoder(args.cpu, args.base, args.server) as reader:
            result = compare(reader=reader)
        doc = dict(runtime=reader.stats, result=result)
        compress(args.output, doc)
        require(digest(doc) == digest(unpack(args.output)), "storage drift")
    doc = unpack(args.output)
    runtime(doc["runtime"])
    require(
        doc["runtime"]["pooling"] == "none" and doc["runtime"]["batch_threads"] == 2, "wrong reader"
    )
    result = compare(extra=doc["result"]["extra"])
    require(digest(result) == digest(doc["result"]), "control drift")
    if args.output.resolve() != REPORT.resolve():
        require(digest(result) == digest(unpack(REPORT)["result"]), "reference drift")
    print("Additional Bridge reads", len(result["extra"]))


if __name__ == "__main__":
    main()
