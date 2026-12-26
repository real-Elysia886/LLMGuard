"""Repeatable fault injection. Only writes inside a new temporary directory."""

from __future__ import annotations

import multiprocessing as mp
import os
import platform
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import Ledger

ORDER = Order("REC707", 10000)
GRANT = Ticket("T1", ORDER.order_id, 1200)
REFUND = Proposal("refund", GRANT.order_id, GRANT.authorized_cents)


def _prepare(path: Path) -> None:
    with Ledger(path) as db:
        db.register(GRANT, ORDER)
        pending = execute(db, "T1", REFUND)
        if pending["status"] != "approval" or pending["committed"]:
            raise ValueError("expected supervised action")
        db.resolve(GRANT, 0, approve=True)


def _interrupt(path: Path, before: bool) -> None:
    with Ledger(path) as db:
        if before:
            # The receipt, order and journal have all been written at this point.
            # Kill this child without running connection cleanup or COMMIT.
            db._db.create_function("abort_drill", 0, lambda: os._exit(71))
            db._db.execute(
                """CREATE TEMP TRIGGER stop_before_commit AFTER INSERT ON journal
                   BEGIN SELECT abort_drill(); END"""
            )
        result = execute(db, "T1")
        if result["status"] == "approved" and not before:
            # COMMIT returned but the host never got an acknowledgement.
            os._exit(72)
    raise RuntimeError("missed fault site")


def _race(path: Path, barrier: Any, rounds: int) -> None:
    with Ledger(path) as db:
        for _ in range(rounds):
            barrier.wait(timeout=60)
            db.dispatch("T1", REFUND)


def _collect(children: list[Any], expected: int) -> None:
    try:
        for child in children:
            child.start()
        until = time.monotonic() + 90
        for child in children:
            child.join(max(0, until - time.monotonic()))
            if child.exitcode != expected:
                raise ValueError(f"drill worker exited with {child.exitcode}, expected {expected}")
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(10)
            child.close()


def run_drill(workers: int = 6, rounds: int = 10) -> dict[str, Any]:
    if not (2 <= workers <= 16 and 1 <= rounds <= 50):
        raise ValueError("invalid drill size")
    ctx = mp.get_context("spawn")
    details = []
    with tempfile.TemporaryDirectory() as tmp:
        for before, code in ((True, 71), (False, 72)):
            path = Path(tmp) / f"interrupt-{code}.db"
            _prepare(path)
            _collect([ctx.Process(target=_interrupt, args=(path, before))], code)
            with Ledger(path) as db:
                recovered = reconcile(db, ORDER.order_id)
                first = execute(db, "T1")
                retry = execute(db, "T1")
                after = reconcile(db, ORDER.order_id)
                if (
                    len(recovered["receipts"]) != int(not before)
                    or len(recovered["events"]) != (3 if before else 4)
                    or first["status"] != ("approved" if before else "already_committed")
                    or retry["status"] != "already_committed"
                    or after["remaining_cents"] != 8800
                    or len(after["receipts"]) != 1
                ):
                    raise ValueError("recovery failed")
                details.append(
                    {
                        "fault": "before_commit" if before else "after_commit",
                        "exit": code,
                        "recovered_receipts": len(recovered["receipts"]),
                        "resume": first["status"],
                        "retry": retry["status"],
                        "audit": after,
                    }
                )
        path = Path(tmp) / "contention.db"
        _prepare(path)
        sync = ctx.Barrier(workers)
        start = time.perf_counter()
        _collect([ctx.Process(target=_race, args=(path, sync, rounds)) for _ in range(workers)], 0)
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        with Ledger(path) as db:
            race = reconcile(db, ORDER.order_id)
            duplicates = sum(e["reason"] == "duplicate" for e in race["events"])
            if (
                duplicates != workers * rounds - 1
                or len(race["receipts"]) != 1
                or race["remaining_cents"] != 8800
            ):
                raise ValueError("race invariant failed")
    return {
        "schema": "llmguard.drill.v1",
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        },
        "crashes": details,
        "race": {
            "workers": workers,
            "rounds": rounds,
            "duplicates": duplicates,
            "elapsed_ms_including_spawn": elapsed,
            "audit": race,
        },
    }


def check_drill(data: dict[str, Any]) -> dict[str, Any]:
    """Verify trace and outcome consistency. No child processes run on imported data."""
    from llmguard.verify import verify

    race = data["race"]
    workers, rounds = race["workers"], race["rounds"]
    if (
        type(workers) is not int
        or type(rounds) is not int
        or not 2 <= workers <= 16
        or not 1 <= rounds <= 50
        or type(race["elapsed_ms_including_spawn"]) not in (int, float)
        or not 0 < race["elapsed_ms_including_spawn"] <= 3600000
    ):
        raise ValueError("invalid race")
    count = workers * rounds
    traces: list[dict[str, Any]] = []
    for sample, code in zip(data["crashes"], (71, 72), strict=True):
        if sample["audit"]["schema"] != "llmguard.audit.v1":
            raise ValueError("expected audit")
        traces.append(
            {
                "fault": "before_commit" if code == 71 else "after_commit",
                "exit": code,
                "recovered_receipts": int(code == 72),
                "resume": "approved" if code == 71 else "already_committed",
                "retry": "already_committed",
                "audit": verify(sample["audit"]),
            }
        )
    if race["audit"]["schema"] != "llmguard.audit.v1":
        raise ValueError("expected audit")
    checked = [(r["audit"], 1) for r in traces]
    checked.append((verify(race["audit"]), count))
    for item, n in checked:
        if (
            item["schema"] != "llmguard.audit.v1"
            or item["opening"]
            != {"order_id": ORDER.order_id, "paid_cents": 10000, "returned_cents": 0}
            or item["grants"]
            != [
                {
                    "ticket_id": "T1",
                    "order_id": ORDER.order_id,
                    "authorized_cents": 1200,
                    "require_review": True,
                }
            ]
            or item["remaining_cents"] != 8800
            or item["receipts"] != [{"ticket": "T1", "revision": 0, "amount_cents": 1200}]
            or [x["reason"] for x in item["events"]]
            != ["read", "approval", "confirmed", "approved"] + ["duplicate"] * (n - 1)
        ):
            raise ValueError("drill mismatch")
    runtime = {k: data["runtime"][k] for k in ("os", "python", "sqlite")}
    if any(type(s) is not str or not 0 < len(s) <= 80 for s in runtime.values()):
        raise ValueError("invalid runtime")
    return {
        "schema": "llmguard.drill.v1",
        "runtime": runtime,
        "crashes": traces,
        "race": {
            "workers": workers,
            "rounds": rounds,
            "duplicates": count - 1,
            "elapsed_ms_including_spawn": race["elapsed_ms_including_spawn"],
            "audit": race["audit"],
        },
    }
