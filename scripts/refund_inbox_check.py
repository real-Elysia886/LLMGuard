"""Replay the inbox across SQLite connections or measure it once with the local Q8."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_advice import reviewer
from scripts.refund_agent import Router
from scripts.refund_agent_data import fresh
from scripts.refund_agent_dialogues import require
from scripts.refund_agent_eval import MANIFEST, RESULT
from scripts.refund_deploy import FROZEN, latency
from scripts.refund_eval import read, write
from scripts.refund_inbox import Inbox
from scripts.refund_inquiries import LOCK as INQUIRY
from scripts.refund_inquiries import OUTPUT, RUN, holdout
from scripts.refund_intent_data import digest, stress
from scripts.refund_intent_eval import PLAN, TRIAL
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_trial import LOCK

RECORD = Path("evidence/refund-inbox.json")


def elapsed(start):
    return round((time.perf_counter_ns() - start) / 1e6, 5)


def partitions():
    yield "inquiry", holdout(), read(RUN)["live"], read(INQUIRY)["lengths"]
    yield "test", stress(), read(TRIAL)["live"], read(PLAN)["lengths"]
    yield "previous", fresh(), read(RESULT)["live"]["v3"], read(MANIFEST)["lengths"]


def exercise(
    name, items, original, lengths, expected, router, student, worker, host, encoder, head
):
    queue = Inbox(worker, router, student)
    records = {}
    watch = {}
    opened = set()
    calls = 0
    for row in items:
        ticket = Ticket(row.key, row.order, row.cents)
        host.register(ticket, None if row.order in opened else Order(row.order, 10000))
        opened.add(row.order)
        require(host.receive(row.key).decision.reason == "received", row.key)
        trace = original[row.key]
        start_calls = calls

        def tokenize(text, row=row):
            require(text == row.text, row.key)
            length = lengths[row.key]
            ids = encoder.tokens(text) if encoder else range(length)
            require(len(ids) == length, row.key)
            return ids

        def infer(ids, trace=trace, row=row, previous=start_calls):
            nonlocal calls
            require(calls == previous and trace["calls"] == 1, row.key)
            calls += 1
            return predict(encoder.embed(ids), head) if encoder else trace["teacher"]

        start = time.perf_counter_ns()
        obs = queue.submit(row.key, row.message, tokenize, infer)
        watch[row.key] = elapsed(start)
        require(calls == start_calls + trace["calls"] and not obs["stale"], row.key)
        require(obs["eligible"] == trace["keep"] and obs["advice"] == trace["advice"], row.key)
        require(
            digest(obs["decision"]) == digest({k: v for k, v in trace.items() if k != "ms"}),
            row.key,
        )
        checksum = digest(obs["triage"])
        require(checksum == digest(expected["predictions"][row.key]["advisory"]), row.key)
        records[row.key] = dict(decision=obs["decision"], note_sha256=checksum)

    budget = expected["budget"]
    start = time.perf_counter_ns()
    first = queue.top(budget)
    first_ms = elapsed(start)
    require(
        first == expected["queues"]["revised"]["ids"] and calls == expected["v3"]["calls"], name
    )
    canceled = [first[0], first[-1]]
    for key in canceled:
        require(queue.inspect(key) is not None, key)
        require(host.receive(key, follow_up=True).decision.reason == "suspended", key)
        require(queue.inspect(key) is None, key)
    start = time.perf_counter_ns()
    last = queue.top(budget)
    refresh_ms = elapsed(start)
    ranked = sorted(
        (
            r
            for r in items
            if r.key not in canceled and expected["predictions"][r.key]["advisory"]["review_pool"]
        ),
        key=lambda r: (-expected["predictions"][r.key]["revised"]["priority"], r.text),
    )
    require(last == [r.key for r in ranked[:budget]] and len(last) == budget, name)
    for row in ranked[:budget]:
        require(
            queue.inspect(row.key)
            == dict(
                masked=row.text, priority=expected["predictions"][row.key]["revised"]["priority"]
            ),
            row.key,
        )
    require(queue.top(budget) == last and all(queue.inspect(k) is None for k in canceled), name)
    require(calls == expected["v3"]["calls"] and host.counts() == (len(items) + 2, 0), name)
    audits = {}
    for oid in sorted(opened):
        audit = reconcile(host, oid)
        require(
            audit == verify_audit(audit)
            and not audit["receipts"]
            and audit["remaining_cents"] == 10000,
            oid,
        )
        audits[oid] = digest(audit)
    return (
        dict(
            records=records,
            calls=calls,
            first=first,
            canceled=canceled,
            last=last,
            promoted=[k for k in last if k not in first],
            audit_sha256=audits,
            receipts=0,
        ),
        dict(ms=watch, first_ms=first_ms, refresh_ms=refresh_ms),
    )


def scenario(encoder=None, head=None):
    router = Router(read(LOCK))
    model = reviewer()
    groups = read(OUTPUT)["result"]["groups"]
    evidence = {}
    timing = {}
    with TemporaryDirectory() as tmp:
        for name, items, original, lengths in partitions():
            path = Path(tmp) / (name + ".sqlite")
            with Ledger(path) as worker, Ledger(path) as host:
                evidence[name], timing[name] = exercise(
                    name,
                    items,
                    original,
                    lengths,
                    groups[name],
                    router,
                    model,
                    worker,
                    host,
                    encoder,
                    head,
                )
    return evidence, timing


def summarize(groups, timing):
    require(set(groups) == set(timing), "timing groups")
    summary = {}
    for name, g in groups.items():
        t = timing[name]
        require(
            set(t) == {"first_ms", "refresh_ms", "ms"} and set(t["ms"]) == set(g["records"]), name
        )
        require(
            all(
                type(n) in (int, float) and math.isfinite(n) and n > 0
                for n in [t["first_ms"], t["refresh_ms"], *t["ms"].values()]
            ),
            name,
        )
        summary[name] = dict(
            calls=g["calls"],
            admission=latency(list(t["ms"].values())),
            first_ms=t["first_ms"],
            refresh_ms=t["refresh_ms"],
            canceled=g["canceled"],
            promoted=g["promoted"],
            receipts=g["receipts"],
        )
    return summary


def measure(cpu, base, server, output):
    if output.exists():
        raise FileExistsError("choose a fresh path")
    ref = read(FROZEN)
    fit = cpu / "fit.json"
    require(sha(fit) == ref["fit"] and sha(server) == ref["runtime"]["server"], "local runtime")
    with runtime(cpu, base, server, ref["build"]["gguf"]) as encoder:
        groups, timing = scenario(encoder, read(fit)["head"])
    write(
        output,
        dict(
            source=sha(OUTPUT),
            runtime=encoder.stats,
            groups=groups,
            timing=timing,
            summary=summarize(groups, timing),
        ),
    )


def verify(path=RECORD):
    report = parse(path.read_text(encoding="utf8"))
    stats = report["runtime"]
    ref = read(FROZEN)["runtime"]
    require(
        report["source"] == sha(OUTPUT)
        and stats["threads"] == 2
        and stats["minimum_available_mib"] >= 1024
        and all(stats[k] == ref[k] for k in ("tokenizers", "server")),
        "runtime",
    )
    groups, _ = scenario()
    require(digest(report["groups"]) == digest(groups), "inbox evidence")
    summary = summarize(groups, report["timing"])
    require(digest(report["summary"]) == digest(summary), "inbox report")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--output", type=Path, default=RECORD)
    arguments(p)
    args = p.parse_args()
    if args.measure:
        measure(args.cpu, args.base, args.server, args.output)
    print(verify(args.output))
