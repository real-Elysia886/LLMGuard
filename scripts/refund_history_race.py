"""Check real overlapping SQLite changes during a two-thread Q8 inference."""

from __future__ import annotations

import argparse
import base64
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from llmguard.audit import verify_audit
from scripts.qwen_base import sha
from scripts.refund_eval import read
from scripts.refund_history import HistoryAgent, HistoryLedger
from scripts.refund_history_check import check_audit, rival, setup
from scripts.refund_history_data import TRIAL, groups
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

TARGET = DATA / "refund-history-race.json"
KEYS = ("HSZ012-2", "HSE005-2", "HSZ002-2", "HSE001-2")
CASES = ("open", "paid", "withdraw")


def selection():
    return {r.key: r for r in groups()["direct"] if r.key in KEYS}


def overlap(path, agent, r, enc, mode):
    started = Event()
    ts = {}
    saved = []

    def infer(ids):
        ts["start"] = time.perf_counter_ns()
        started.set()
        v = enc.embed(ids)
        ts["end"] = time.perf_counter_ns()
        saved.append(base64.b64encode(PACK.pack(*v)).decode())
        return v

    def unexpected(_):
        raise AssertionError("repeat inference")

    with (
        HistoryLedger(path) as db,
        HistoryLedger(path) as other,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        setup(db, r, "fresh")
        f = pool.submit(agent.observe, db, "A", r.message, enc.tokens, infer, ask=True)
        if not started.wait(10):
            f.result()
            raise ValueError("no inference")
        ts["begin"] = time.perf_counter_ns()
        if mode == "withdraw":
            other.receive("A", follow_up=True)
        else:
            rival(other, r.order, paid=mode == "paid")
        ts["committed"] = time.perf_counter_ns()
        outcome = f.result(timeout=60)
        retry = [
            agent.observe(db, "A", r.message, unexpected, unexpected, ask=True) for _ in range(2)
        ]
        return dict(
            ns={k: v - ts["start"] for k, v in ts.items()},
            vectors=saved,
            outcome=outcome,
            retry=retry,
            audit=check_audit(db, r, "S" if mode == "paid" else None),
        )


def measure(a):
    require(not a.path.exists(), "new target required")
    agent = HistoryAgent()
    with TemporaryDirectory() as folder, encoder_for(a.cpu, a.base, a.server) as (enc, _):
        results = {
            k: {m: overlap(Path(folder) / (k + m + ".db"), agent, r, enc, m) for m in CASES}
            for k, r in selection().items()
        }
    save(a.path, dict(runtime=enc.stats, cases=results, source=sha(TRIAL)))


def check(path=TARGET):
    doc = read(path)
    runtime(doc["runtime"])
    require(doc["source"] == sha(TRIAL) and set(doc["cases"]) == set(KEYS), "inventory")
    records = unpack(TRIAL)["records"]
    result = {}
    for key, r in selection().items():
        cases = doc["cases"][key]
        require(set(cases) == set(CASES), "cases")
        rec = records[key]
        require(rec["action"] == ("propose" if key in KEYS[:2] else "ask"), "baseline")
        for mode, row in cases.items():
            ns = row["ns"]
            require(
                0 == ns["start"] <= ns["begin"] < ns["committed"] < ns["end"],
                "overlap " + key + mode,
            )
            result[key + "_" + mode] = [round(ns[x] / 1e6, 3) for x in ("committed", "end")]
            require(row["vectors"] == [rec["vector"]], "vector mismatch")
            retry = {
                "open": ("review", "other_open"),
                "paid": ("review", "prior_refund"),
                "withdraw": ("discard", "not_new"),
            }[mode]
            require(
                row["retry"] == [dict(action=retry[0], reason=retry[1], calls=0, tokens=0)] * 2,
                "retry",
            )
            with HistoryLedger() as db:
                setup(db, r, "fresh")
                if mode == "withdraw":
                    db.receive("A", follow_up=True)
                else:
                    rival(db, r.order, paid=mode == "paid")
                audit = check_audit(db, r, "S" if mode == "paid" else None)
                require(digest(verify_audit(row["audit"])) == digest(audit), "audit")
            expected = dict(
                action="discard",
                reason="order_changed",
                calls=1,
                tokens=rec["tokens"],
                status_score=None,
                baseline=rec["action"] if mode == "open" else "discard",
            )
            require(
                row["outcome"] == expected,
                "stale outcome " + key + mode + " " + str(row["outcome"]),
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--path", type=Path, default=TARGET)
    a = p.parse_args()
    if a.measure:
        measure(a)
    print(check(a.path))
