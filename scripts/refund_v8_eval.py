"""Replay all reply policies, comparing calibrated heads with the fixed label midpoint."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Proposal, Ticket
from llmguard.research_host import handle_request
from llmguard.verify import verify
from scripts.refund_clarify import decide, lexical
from scripts.refund_clarify_collect import check, digest, load, save, unpack
from scripts.refund_clarify_eval import latency
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_v7_collect import FOLDER, NEW
from scripts.refund_v8_collect import DEST, PHASES, READERS, validate, validate_lock
from scripts.refund_v8_data import LABELS, LANGS, neighbors


def replay(row, choice):
    """A false suggestion must never acquire a successor or get sent for review."""
    ticket = Ticket("MAIN", row["order"], row["cents"])
    oid, cents = ticket.order_id, ticket.authorized_cents
    seen = []

    def suggest(t):
        seen.append(t)
        if choice is None:
            raise ValueError("invalid")
        return bool(choice)

    with FormLedger() as db:
        db.register(ticket, Order(oid, 10000))
        first = handle_request(db, "MAIN", f"{oid} 请退款。", clarifier=lambda t: decide(t, 1))
        check(
            first.get("question_code") == "amount" and not first["execution"]["events"],
            "fixed form",
        )
        advice = db.review_amount("MAIN", row["text"], suggest)
        check(
            seen == ([row["visible"]] if row["reachable"] else [])
            and advice.called == row["reachable"]
            and advice.confirm == (row["reachable"] and choice == 1),
            "host eligibility",
        )
        sent = advice.confirm and row["tag"] == "selected"
        expected = ["received", "clarification"]
        if sent:
            child = Ticket("NEXT", oid, cents)
            db.reissue(ticket, child, 0)
            result = handle_request(db, "NEXT", f"{oid} 请退我{cents // 100}元。")["execution"]
            tools = [Proposal.from_object(e["action"]) for e in result["events"]]
            check(
                result["next"] == "review"
                and tools == [Proposal("lookup", oid), Proposal("refund", oid, cents)],
                "tools",
            )
            db.resolve(child, 0, approve=True)
            handle_request(db, "NEXT", "撤回", follow_up=True)
            check(execute(db, "NEXT")["status"] == "declined", "withdrawal")
            expected += ["reissued", "received", "read", "approval", "confirmed", "suspended"]
        else:
            if advice.confirm:
                db.close_form(ticket)
            check(db.recovery("MAIN")["next"] == "closed", "termination")
            expected.append("declined")
        record = reconcile(db, oid)
        verified = verify(record)
        check(
            not verified["receipts"]
            and verified["remaining_cents"] == 10000
            and [e["reason"] for e in record["events"]] == expected,
            "ledger",
        )
        return dict(called=advice.called, confirm=advice.confirm, sent=sent, events=expected)


def rate(rows, decisions, language=None):
    keys = [k for k, r in rows.items() if not language or r["lang"] == language]
    correct = {k: decisions[k] == int(rows[k]["tag"] == "selected") for k in keys}
    groups = {k.rsplit("-", 1)[0] for k in keys}
    passed = sorted(g for g in groups if all(correct[g + "-" + tag] for tag in LABELS))
    counts = {t: sum(decisions[k] == 1 for k in keys if rows[k]["tag"] == t) for t in LABELS}
    return dict(
        **counts,
        invalid=sum(decisions[k] is None for k in keys),
        right=sum(correct.values()),
        n=len(groups),
        complete=len(passed),
        passed=passed,
    )


def compare(a, b):
    wins = set(a["passed"])
    baseline = set(b["passed"])
    diff = [
        sum((f"T{i:02}-{lg}" in wins) - (f"T{i:02}-{lg}" in baseline) for lg in LANGS)
        for i in range(16)
    ]
    rng = random.Random(20261229)
    draws = sorted(sum(rng.choices(diff, k=16)) for _ in range(10000))
    return dict(delta=sum(diff), interval=[draws[249], draws[9749]], clusters=diff)


def score(rows, heads, docs, arm, zero, cache):
    head = None if arm == "general7" else heads[arm]
    threshold = None if head is None else 0 if zero else head["selected"]["threshold"]
    scores = {}
    raw = {}
    actual = {}
    for k, row in rows.items():
        if head is None:
            choice = docs[arm]["records"][k]["out"]
        else:
            x = (
                lexical(row["visible"])
                if arm == "words"
                else unpack(docs[arm]["records"][k]["out"])
            )
            scores[k] = logit(head["head"], x)
            choice = int(threshold is not None and scores[k] >= threshold)
        raw[k] = choice
        # A ledger trajectory is deterministic given this answer and this action.
        if (k, choice) not in cache:
            cache[k, choice] = replay(row, choice)
        trace = cache[k, choice]
        actual[k] = choice if trace["called"] else 0
    return dict(
        threshold=threshold,
        scores=scores,
        raw=raw,
        actual=actual,
        model=rate(rows, raw),
        host=rate(rows, actual),
        languages={lg: rate(rows, actual, lg) for lg in LANGS},
    )


def evaluate(folder):
    lock = load(folder / "lock.json.gz")
    validate_lock(lock)
    rows = lock["spec"]["rows"]
    heads = load(FOLDER / "heads.json.gz")["arms"]
    check(digest(load(FOLDER / "heads.json.gz")) == lock["spec"]["heads"], "heads")
    cache: dict[Any, Any] = {}
    runs: dict[str, Any] = {}
    for phase in PHASES:
        docs = {}
        for arm in READERS:
            doc = load(folder / f"{arm}-{phase}.json.gz")
            validate(doc, lock, arm, phase)
            docs[arm] = doc
        results = {arm: score(rows, heads, docs, arm, False, cache) for arm in (*READERS, "words")}
        results.update(
            {arm + "_zero": score(rows, heads, docs, arm, True, cache) for arm in ("compact", *NEW)}
        )
        runs[phase] = dict(
            arms=results,
            sources={k: digest(d) for k, d in docs.items()},
            timing={k: latency(d, len(rows)) for k, d in docs.items()},
        )
    a, b = [runs[p]["arms"] for p in PHASES]
    changed = {arm: sum(v != b[arm]["raw"][k] for k, v in r["raw"].items()) for arm, r in a.items()}
    pairs = {arm: compare(a[arm + "_zero"]["host"], a[arm]["host"]) for arm in ("compact", *NEW)}
    base = compare(a["s411_zero"]["host"], a["compact_zero"]["host"])
    passed = (
        pairs["s411"]["interval"][0] > 0
        and not changed["s411_zero"]
        and all(
            not r["s411_zero"]["model"]["invalid"]
            and max(r["s411_zero"]["host"][tag] for tag in LABELS[1:]) <= 2
            for r in (a, b)
        )
    )
    return dict(
        lock=digest(lock),
        neighbors=neighbors(rows),
        runs=runs,
        changes=changed,
        pairs=pairs,
        same_threshold=base,
        gate=passed,
        paths={k + "." + str(v): r for (k, v), r in cache.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("report", "verify"))
    p.add_argument("--folder", type=Path, default=DEST)
    args = p.parse_args()
    report = evaluate(args.folder)
    dest = args.folder / "report.json.gz"
    if args.phase == "report":
        save(dest, report)
    else:
        check(digest(load(dest)) == digest(report), "report drift")
    for arm, r in report["runs"]["first"]["arms"].items():
        print(arm, {k: v for k, v in r["host"].items() if k != "passed"}, report["changes"][arm])
    print("gate", report["gate"], report["pairs"]["s411"], digest(report))
