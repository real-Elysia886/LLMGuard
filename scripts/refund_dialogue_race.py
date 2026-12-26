"""Verify stale suggestions from rounds five and six using two independent connections."""

from __future__ import annotations

import argparse
import base64
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from llmguard.audit import verify_audit
from llmguard.guard import Order, Ticket
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import ROUNDS, unexpected
from scripts.refund_eval import read
from scripts.refund_history_check import check_audit, rival, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

TARGET = DATA / "refund-dialogue-race.json"
KEYS = {
    "fifth": ("GWZ007-0", "GWE005-0", "GWZ003-4", "GWE003-4"),
    "joint": ("JDZ005-0", "JDE002-0", "JDZ011-4", "JDE014-4"),
}
MODES = ("withdraw", "sibling", "draft", "form", "unrelated")


def change(db, r, mode):
    if mode == "withdraw":
        db.receive("A", follow_up=True)
    elif mode == "sibling":
        rival(db, r.order)
    elif mode == "draft":
        db.checkpoint("A", candidate(r.message).proposal)
    elif mode == "form":
        db.ask(db.state("A").ticket, "intent")
    elif mode == "unrelated":
        db.register(Ticket("U", "YY321", 500), Order("YY321", 2000))
        db.receive("U")
    else:
        raise ValueError("unknown change")


def trace(db, r, mode):
    row = dict(audit=check_audit(db, r))
    if mode == "unrelated":
        from llmguard.audit import reconcile

        row["independent"] = reconcile(db, "YY321")
    if mode == "draft":
        row["checkpoint"] = db.checkpoint("A").public(db.state("A").ticket)
    return row


def overlap(path, agent, r, enc, mode):
    started = Event()
    ts = {}
    vectors = []

    def infer(ids):
        ts["start"] = time.perf_counter_ns()
        started.set()
        v = enc.embed(ids)
        ts["end"] = time.perf_counter_ns()
        vectors.append(base64.b64encode(PACK.pack(*v)).decode())
        return v

    with (
        CooperativeLedger(path) as db,
        CooperativeLedger(path) as other,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        setup(db, r, "fresh")
        f = pool.submit(agent.observe, db, "A", r.message, enc.tokens, infer, ask=True)
        if not started.wait(10):
            f.result()
            raise ValueError("no inference")
        ts["begin"] = time.perf_counter_ns()
        change(other, r, mode)
        ts["committed"] = time.perf_counter_ns()
        outcome = f.result(timeout=60)
        # Simulate normal host persistence for the unaffected control only.
        if mode == "unrelated" and outcome["action"] == "propose":
            db.checkpoint("A", candidate(r.message).proposal)
        retry = [
            agent.observe(db, "A", r.message, unexpected, unexpected, ask=True) for _ in range(2)
        ]
        return dict(
            ns={k: v - ts["start"] for k, v in ts.items()},
            vectors=vectors,
            outcome=outcome,
            retry=retry,
            **trace(db, r, mode),
        )


def selection(name):
    return {r.key: r for rows in ROUNDS[name][2]().values() for r in rows if r.key in KEYS[name]}


def measure(a):
    require(not a.path.exists(), "new target required")
    results = {}
    with TemporaryDirectory() as folder, encoder_for(a.cpu, a.base, a.server) as (enc, _):
        for name, (trial, _, _, cls) in ROUNDS.items():
            agent = cls()
            cases = {}
            for key, r in selection(name).items():
                cases[key] = {
                    m: overlap(Path(folder) / (key + m + ".db"), agent, r, enc, m) for m in MODES
                }
                print(name, key, flush=True)
            results[name] = dict(source=sha(trial), cases=cases)
    save(a.path, dict(runtime=enc.stats, results=results))


def validate(r, row, rec, mode):
    ns = row["ns"]
    require(
        0 == ns["start"] <= ns["begin"] < ns["committed"] < ns["end"], "no overlap " + r.key + mode
    )
    require(row["vectors"] == [rec["vector"]], "changed vector")
    why = {
        "withdraw": "not_new",
        "draft": "existing_draft",
        "form": "not_new",
        "sibling": "other_open",
        "unrelated": "existing_draft" if rec["action"] == "propose" else "not_new",
    }[mode]
    retry = dict(action="review" if mode == "sibling" else "discard", reason=why, calls=0, tokens=0)
    require(row["retry"] == [retry] * 2, "retry " + r.key)
    expected = dict(action="discard", reason="order_changed", calls=1, tokens=rec["tokens"])
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        change(db, r, mode)
        if mode == "unrelated":
            expected = {k: v for k, v in rec.items() if k not in ("vector", "ms")}
            if rec["action"] == "ask":
                expected["question"] = "intent"
                db.ask(db.state("A").ticket, "intent")
            else:
                db.checkpoint("A", candidate(r.message).proposal)
        require(
            digest(expected) == digest(row["outcome"]), "incorrect response " + r.key + " " + mode
        )
        witness = trace(db, r, mode)
        for k in ("audit", "independent"):
            if k in row:
                verify_audit(row[k])
        require(
            set(row) == set(witness) | {"vectors", "outcome", "ns", "retry"}
            and all(digest(row[k]) == digest(v) for k, v in witness.items()),
            "audit drift",
        )
    return [round(ns[k] / 1e6, 3) for k in ("committed", "end")]


def check(path=TARGET):
    doc = read(path)
    runtime(doc["runtime"])
    require(set(doc["results"]) == set(ROUNDS), "rounds")
    times = {}
    for name, results in doc["results"].items():
        trial = ROUNDS[name][0]
        records = unpack(trial)["records"]
        require(
            results["source"] == sha(trial) and set(results["cases"]) == set(KEYS[name]), "coverage"
        )
        for key, r in selection(name).items():
            rec = records[key]
            require(
                rec["action"] == ("ask" if key in KEYS[name][:2] else "propose")
                and rec["calls"] == 1,
                "baseline",
            )
            rows = results["cases"][key]
            require(set(rows) == set(MODES), "changes")
            times[key] = {m: validate(r, row, rec, m) for m, row in rows.items()}
    require(len(times) == sum(len(v) for v in KEYS.values()), "missing examples")
    return times


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--path", type=Path, default=TARGET)
    a = p.parse_args()
    if a.measure:
        measure(a)
    print(check(a.path))
