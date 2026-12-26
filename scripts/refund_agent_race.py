"""Check an actual Q8 call overlapping withdrawal through another SQLite connection."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from llmguard.agent import execute
from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_agent_dialogues import SEEDS, require
from scripts.refund_agent_eval import MANIFEST, RESULT, inputs
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read, write
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_scenarios import scenarios

RACE = Path("evidence/refund-agent-race.json")


def cases():
    return [r for r in scenarios("context") if r.key in SEEDS]


def overlap(path, router, row, tokenize, infer):
    """Mark the inference interval, with no sleeping or waiting inside inference."""
    ticket = Ticket("RACE", row.order, row.cents)
    started = Event()
    times = {}

    def review(ids):
        times["start"] = time.perf_counter_ns()
        started.set()
        score = infer(ids)
        times["finish"] = time.perf_counter_ns()
        return score

    with Ledger(path) as worker, Ledger(path) as host, ThreadPoolExecutor(max_workers=1) as pool:
        worker.register(ticket, Order(row.order, 10000))
        worker.receive(ticket.ticket_id)
        future = pool.submit(
            router.observe, worker, ticket.ticket_id, row.message, tokenize, review
        )
        if not started.wait(5):
            future.result()
            raise ValueError("expected an encoder call")
        times["intake"] = time.perf_counter_ns()
        outcome = host.receive(ticket.ticket_id, follow_up=True)
        times["withdrawn"] = time.perf_counter_ns()
        result = future.result(timeout=60)
        require(outcome.decision.reason == "suspended", row.key)
        require(execute(worker, ticket.ticket_id)["status"] == "declined", row.key)
        return dict(
            result=result,
            ns={k: t - times["start"] for k, t in times.items()},
            audit=reconcile(host, row.order),
        )


def check(record):
    stats = record["runtime"]
    ref = read(FROZEN)
    require(
        record["trial"] == sha(RESULT)
        and stats["threads"] == 2
        and stats["minimum_available_mib"] >= 1024
        and all(stats[k] == ref["runtime"][k] for k in ("tokenizers", "server")),
        "runtime",
    )
    live = read(RESULT)["live"]["v3"]
    require(set(record["cases"]) == set(SEEDS), "coverage")
    for row in cases():
        batch = record["cases"][row.key]
        ns = batch["ns"]
        require(0 == ns["start"] <= ns["intake"] < ns["withdrawn"] < ns["finish"], "overlap")
        trace = batch["result"]
        old = dict(live[row.key])
        old.pop("ms")
        require(abs(old["teacher"] - trace["decision"]["teacher"]) < 1e-5, row.key)
        old["teacher"] = trace["decision"]["teacher"]
        require(
            trace
            == dict(
                decision=old, end_phase="withdrawn", stale=True, advice="discard", eligible=False
            ),
            row.key,
        )
        audit = batch["audit"]
        require(
            audit == verify_audit(audit)
            and not audit["receipts"]
            and audit["remaining_cents"] == 10000
            and audit["opening"]["order_id"] == row.order
            and [e["reason"] for e in audit["events"]] == ["received", "suspended"],
            row.key,
        )
    return {
        k: {name: round(t / 1e6, 3) for name, t in x["ns"].items()}
        for k, x in record["cases"].items()
    }


def measure(cpu, base, server, output):
    if output.exists():
        raise FileExistsError("choose an unused output")
    _, ref, _, routers = inputs(MANIFEST)
    fit = cpu / "fit.json"
    if sha(fit) != ref["fit"] or sha(server) != ref["runtime"]["server"]:
        raise ValueError("changed Q8 head or server")
    head = read(fit)["head"]
    with (
        TemporaryDirectory() as folder,
        runtime(cpu, base, server, ref["build"]["gguf"]) as encoder,
    ):
        results = {}
        for row in cases():
            results[row.key] = overlap(
                Path(folder) / (row.key + ".sqlite"),
                routers["v3"],
                row,
                encoder.tokens,
                lambda ids: predict(encoder.embed(ids), head),
            )
        write(output, dict(trial=sha(RESULT), runtime=encoder.stats, cases=results))


def verify(path=RACE):
    return check(parse(path.read_text(encoding="utf8")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--output", type=Path, default=RACE)
    arguments(p)
    args = p.parse_args()
    if args.measure:
        measure(args.cpu, args.base, args.server, args.output)
    print("Verified overlap in ms", verify(args.output))
