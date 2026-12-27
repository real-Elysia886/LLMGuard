"""Replay the complete previous suite. Only the 1,403 original holds need new Q8 evidence."""

from __future__ import annotations

import argparse

from scripts.qwen_base import sha
from scripts.refund_bridge_eval import OUTPUT, historical
from scripts.refund_bridge_model import LIVE
from scripts.refund_cooperation_eval import one
from scripts.refund_eval import read
from scripts.refund_focus import FocusAgent
from scripts.refund_focus_eval import NEW, PRIOR, archive, path
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_sequence_data import groups
from scripts.refund_sequence_eval import LOCK, TRIAL
from scripts.refund_sequence_replay import LIMIT, stats
from scripts.refund_sequence_replay import NEW as SEQUENCE
from scripts.refund_sequence_services import book, catalog
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_replay import callbacks, stub
from scripts.refund_transfer_check import unpack

REPORT = FOLDER / "focus-history.json.gz"


def history():
    # This report compares the historical candidate approvals, not actual writes.
    # Actual form outcomes are checked separately by refund_bridge_eval.evaluate().
    baseline = historical(details=True)
    require({k: v for k, v in baseline.items() if k != "rows"} == read(OUTPUT), "changed baseline")
    reference = {r["key"]: r for r in baseline["rows"]}
    vectors = {r["key"]: r for r in unpack(LIVE, 16 * 1024**2)["rows"]}
    lengths = read(LOCK)["lengths"]
    rows = [r for part in groups().values() for r in part]
    old = unpack(TRIAL, LIMIT)["live"][SEQUENCE]
    held = [r for r in rows if old[r.key]["reason"] == "context_guard"]
    _, extra = archive("held", held)
    agent = FocusAgent(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=True)
    cases = {}
    for r in rows:
        k = r.key
        prior = old[k]
        expected = stub(prior)
        rec = prior
        if k in reference:
            rec = extra["records"][NEW + "/" + k]
            require(not prior["calls"] and rec["focus"]["prior"] == expected, "reopened call")
            item = vectors[k]
            if rec["calls"]:
                require(
                    item["vector"] == rec["vector"]
                    and item["binding"] == rec["sequence"]["binding"],
                    "Q8 reading changed " + k,
                )
            if reference[k]["host_eligible"]:
                expected.update(calls=1, tokens=item["tokens"])
            if reference[k]["bridge_accept"]:
                expected.update(action="ask", reason="bridge_request")
        d = one(agent, r, lengths[k], *callbacks(r, rec, lengths[k]))
        require(
            d["reason"] != "model_failure"
            and d["calls"] == rec["calls"]
            and d["tokens"] == rec["tokens"],
            "invalid replay " + k,
        )
        if k in reference:
            require(
                digest({a: v for a, v in d.items() if a != "ms"})
                == digest({a: v for a, v in rec.items() if a not in ("ms", "vector")}),
                "held drift " + k,
            )
        if d["action"] != prior["action"]:
            require(
                (k in reference and prior["action"] == "review" and d["reason"] == "focus_request")
                or (
                    prior["reason"] == "supported_defect"
                    and d["action"] == "review"
                    and d["focus"]["veto"] == d["reason"]
                ),
                "unsafe change " + k,
            )
        elif k not in reference:
            require(stub(d) == stub(prior), "different upstream reason " + k)
        cases[k] = {SEQUENCE: stub(prior), PRIOR: expected, NEW: stub(d)}
    arms = (SEQUENCE, PRIOR, NEW)
    return dict(
        schema="llmguard.focus.history.v1",
        inputs=[sha(TRIAL), sha(LIVE), sha(path("held"))],
        all=stats(rows, cases, arms),
        held=stats(held, cases, arms),
        languages={
            lang: stats([r for r in rows if r.lang == lang], cases, arms) for lang in ("zh", "en")
        },
        errors={
            k: [
                r.key
                for r in rows
                if not r.gold and cases[r.key][k]["action"] in ("ask", "propose")
            ]
            for k in arms
        },
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    data = history()
    if args.save:
        compress(REPORT, data)
    require(digest(unpack(REPORT)) == digest(data), "history mismatch")
    print(data["all"], data["errors"], flush=True)
