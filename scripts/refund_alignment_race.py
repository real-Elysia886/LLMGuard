"""Race an actual Q8 result against withdrawal on a second connection, across all three trials."""

from __future__ import annotations

import argparse
import base64
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from llmguard.agent import execute
from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from scripts.qwen_base import sha
from scripts.refund_alignment import AlignmentAgent
from scripts.refund_alignment_data import cohorts
from scripts.refund_alignment_eval import PRIOR_TRIAL, TRIAL
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift import ShiftAgent
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import TRIAL as FIRST
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer import Readouts, TransferAgent
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

TARGET = DATA / "refund-alignment-race.json"
ROUNDS = {
    "shift": (FIRST, ShiftAgent, ("NSZ002-0", "NSE020-0", "NSZ004-2", "NSE001-1")),
    "transfer": (PRIOR_TRIAL, TransferAgent, ("FTZ003-0", "FTE012-1", "FTZ003-1", "FTE002-0")),
    "alignment": (
        TRIAL,
        AlignmentAgent,
        ("MTZ001-0", "MTE002-1", "MTZ001-2", "MTE001-0", "RP05409"),
    ),
}


def selection():
    return {
        r.key: r
        for part in cohorts().values()
        for r in part
        if any(r.key in keys for _, _, keys in ROUNDS.values())
    }


def readout(reader, stage, v):
    score = reader(v)
    if stage == "shift":
        return {k: score[k] for k in ("local", "open", "binary")}
    return score


def overlap(path, agent, r, tokenize, infer):
    began = Event()
    times = {}

    def timed(ids):
        times["start"] = time.perf_counter_ns()
        began.set()
        result = infer(ids)
        times["finish"] = time.perf_counter_ns()
        return result

    with (
        Ledger(path) as worker,
        Ledger(path) as customer,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        worker.register(Ticket("A", r.order, r.cents), Order(r.order, 10000))
        worker.receive("A")
        task = pool.submit(agent.observe, worker, "A", r.message, tokenize, timed, ask=True)
        if not began.wait(10):
            task.result()
            raise ValueError("missing overlapping inference")
        times["intake"] = time.perf_counter_ns()
        outcome = customer.receive("A", follow_up=True)
        times["withdrawn"] = time.perf_counter_ns()
        require(outcome.decision.reason == "suspended", r.key)
        result = task.result(timeout=60)
        retry = [execute(worker, "A")["status"] for _ in range(2)]
        return dict(
            ns={k: t - times["start"] for k, t in times.items()},
            record=result,
            retry=retry,
            audit=reconcile(customer, r.order),
        )


def measure(a):
    require(not a.path.exists(), "choose a new target")
    rows = selection()
    results = {}
    with TemporaryDirectory() as folder, encoder_for(a.cpu, a.base, a.server) as (enc, binary):
        reader = Readouts(binary)
        for name, (_, cls, keys) in ROUNDS.items():
            agent = cls()
            for key in keys:
                saved = []

                def call(ids, stage=name, saved=saved):
                    v = enc.embed(ids)
                    saved.append(base64.b64encode(PACK.pack(*v)).decode("ascii"))
                    return readout(reader, stage, v)

                row = overlap(Path(folder) / (key + ".sqlite"), agent, rows[key], enc.tokens, call)
                results[key] = dict(**row, vectors=saved)
    save(
        a.path,
        dict(runtime=enc.stats, cases=results, sources={k: sha(v[0]) for k, v in ROUNDS.items()}),
    )


def check(path=TARGET):
    data = read(path)
    runtime(data["runtime"])
    rows = selection()
    reader = Readouts(read(BINARY)["head"])
    require(
        set(rows) == set(data["cases"])
        and data["sources"] == {k: sha(v[0]) for k, v in ROUNDS.items()},
        "race inputs",
    )
    timings = {}
    for stage, (trial, cls, keys) in ROUNDS.items():
        live = unpack(trial)["records"]
        ag = cls()
        for i, key in enumerate(keys):
            row = data["cases"][key]
            ns = row["ns"]
            require(
                0 == ns["start"] <= ns["intake"] < ns["withdrawn"] < ns["finish"], "overlap " + key
            )
            require(len(row["vectors"]) == 1 and row["retry"] == ["declined"] * 2, "retry")
            r = rows[key]
            prev = live[key]
            plan, _ = ag.plan(r.message, lambda _, n=prev["tokens"]: [1] * n)
            score = readout(
                reader, stage, PACK.unpack(base64.b64decode(row["vectors"][0], validate=True))
            )
            arms = ag.results(plan, score)
            require(
                arms["guarded"]["action"] == prev["action"] == ("propose" if i < 2 else "ask"),
                "selection " + key,
            )
            require(
                digest(prev["score"]) == digest(score) and digest(prev["arms"]) == digest(arms),
                "different model " + key,
            )
            require(
                digest(row["record"])
                == digest(
                    dict(
                        action="discard",
                        reason="stale",
                        calls=1,
                        tokens=prev["tokens"],
                        plan=plan,
                        score=score,
                        arms=arms,
                    )
                ),
                "late result " + key,
            )
            audit = row["audit"]
            require(
                verify_audit(audit) == audit
                and not audit["receipts"]
                and audit["remaining_cents"] == 10000
                and audit["opening"]["order_id"] == r.order
                and [e["reason"] for e in audit["events"]] == ["received", "suspended"],
                "audit " + key,
            )
            timings[key] = [round(ns[k] / 1e6, 3) for k in ("withdrawn", "finish")]
    return timings


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--path", type=Path, default=TARGET)
    a = p.parse_args()
    if a.measure:
        measure(a)
    print(check(a.path))
