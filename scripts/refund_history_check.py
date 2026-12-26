"""Replay the frozen vocabulary and every order-state counterfactual on SQLite."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

from llmguard.agent import execute
from llmguard.audit import reconcile, verify_audit
from llmguard.guard import Order, Proposal, Ticket
from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_alignment import ARMS
from scripts.refund_deploy import latency
from scripts.refund_eval import read
from scripts.refund_history import HistoryAgent, HistoryLedger
from scripts.refund_history_data import PLAN, STATES, TRIAL, groups, verify_plan
from scripts.refund_intent_data import digest
from scripts.refund_shift import restatement
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import compress, require, totals
from scripts.refund_shift_fit import PACK
from scripts.refund_shift_host import reply
from scripts.refund_transfer_check import replay, runtime, unpack
from scripts.refund_transfer_data import save

REPORT = DATA / "refund-history-report.json"
HOST = DATA / "refund-history-host.json.gz"
STRATEGIES = ("alignment", "status", "host", "combined")
BLOCKED = {"open": "other_open", "paid": "prior_refund"}


def rival(db, oid, *, paid=False, closed=False):
    ticket = Ticket("S", oid, 500)
    db.register(ticket)
    db.receive("S")
    if paid or closed:
        require(
            execute(db, "S", Proposal("refund", oid, 500))["status"] == "approval",
            "sibling approval",
        )
        require(not db.counts()[1], "premature payment")
        db.resolve(ticket, 0, approve=paid)
        if paid:
            require(execute(db, "S")["status"] == "approved", "sibling payment")


def setup(db, r, mode):
    require(mode in STATES, "scenario")
    t = Ticket("A", r.order, r.cents)
    db.register(t, Order(r.order, 10000))
    if mode == "unrelated":
        db.register(Ticket("S", "XX987", 500), Order("XX987", 10000))
        db.receive("S")
    if mode in ("open", "paid", "closed"):
        rival(db, r.order, paid=mode == "paid", closed=mode == "closed")
    db.receive("A")
    return t


def inputs(r, rec, n):
    def tokenize(text):
        require(text == r.text, "different input")
        return [0] * n

    def infer(ids):
        require(len(ids) == rec["tokens"] == n <= 128 and rec["calls"] == 1, "unexpected call")
        return PACK.unpack(base64.b64decode(rec["vector"], validate=True))

    return tokenize, infer


def check_audit(db, r, paid=None):
    report = reconcile(db, r.order)
    receipts = (
        []
        if not paid
        else [dict(ticket=paid, revision=0, amount_cents=500 if paid == "S" else r.cents)]
    )
    require(
        verify_audit(report) == report
        and report["receipts"] == receipts
        and report["remaining_cents"] == 10000 - sum(x["amount_cents"] for x in receipts),
        r.key + " receipts",
    )
    return report


def observe(agent, r, rec, n, mode):
    with HistoryLedger() as db:
        setup(db, r, mode)
        old = db.snapshot(r.order)
        tokenize, infer = inputs(r, rec, n)
        counter = []

        def count(ids):
            counter.append(len(ids))
            return infer(ids)

        result = agent.observe(db, "A", r.message, tokenize, count)
        require(
            old == db.snapshot(r.order)
            and len(counter) == result["calls"]
            and sum(counter) == result["tokens"],
            "side effect or cost",
        )
        audit = check_audit(db, r, "S" if mode == "paid" else None)
        if mode == "unrelated":
            require(len(reconcile(db, "XX987")["events"]) == 1, "unrelated")
        if mode in BLOCKED:
            require(
                result == dict(action="review", reason=BLOCKED[mode], tokens=0, calls=0),
                r.key + " dispatch",
            )
        else:
            require(
                result["calls"] == rec["calls"] and result["baseline"] == rec["action"],
                r.key + " baseline",
            )
            changed = result["action"] != rec["action"]
            veto = result["status_score"] is not None and result["status_score"] >= agent.veto.cut
            require(changed == (veto and rec["action"] in ("ask", "propose")), "veto")
            require(
                (not changed and result["reason"] == rec["reason"])
                or (
                    changed
                    and result["action"] == "review"
                    and result["reason"] == "possible_prior_refund"
                ),
                "promotion",
            )
        return dict(decision=result, audit=audit)


def exercise(agent, r, rec, n, case):
    """Question, form, independent review, then retries or invalidation before reissue."""
    with HistoryLedger() as db:
        a = setup(db, r, "fresh")
        b = Ticket("B", r.order, r.cents)
        start = agent.observe(db, "A", r.message, *inputs(r, rec, n), ask=True)
        require(start.get("question") == "intent" and db.state("A").closed, "form")
        require(execute(db, "A")["status"] == "declined", "old authority")
        if case in BLOCKED:
            rival(db, r.order, paid=case == "paid")

        def unexpected(_):
            raise AssertionError("second inference")

        msg = restatement(r.order, r.cents, r.lang)
        outcome = reply(db, agent, a, 0, msg, b, unexpected, unexpected)
        retry = reply(db, agent, a, 0, msg, Ticket("C", r.order, r.cents), unexpected, unexpected)
        require(retry["reason"] == "form_expired", "duplicate")
        statuses = []
        if case in BLOCKED:
            require(
                outcome["reason"] == "form_expired" and len(db.snapshot(r.order)["states"]) == 2,
                "sibling not blocked",
            )
        else:
            require(
                outcome["action"] == "propose"
                and db.state("B").require_review
                and db.state("B").approved is None
                and db.state("B").seen is None,
                "new ticket",
            )
            statuses.append(execute(db, "B", candidate(msg).proposal)["status"])
            statuses.append(execute(db, "B")["status"])
            require(statuses == ["approval"] * 2 and db.counts()[1] == 0, "approval bypass")
            db.resolve(b, 0, approve=case != "reject")
            if case == "revoke":
                db.receive("B", follow_up=True)
            statuses.extend(execute(db, "B")["status"] for _ in range(2))
            require(
                statuses[2:]
                == (["approved", "already_committed"] if case == "approve" else ["declined"] * 2),
                "review",
            )
        return dict(
            case=case,
            statuses=statuses,
            reason=outcome["reason"],
            audit=check_audit(db, r, {"paid": "S", "approve": "B"}.get(case)),
        )


def summary(rows, items, state):
    out = {}
    for r in rows:
        item = items[r.key]["states"]
        base = item["fresh"]["decision"]
        actual = item[state]["decision"]
        baseline = base["baseline"]
        actions = (
            baseline,
            base["action"],
            "review" if state in BLOCKED else baseline,
            actual["action"],
        )
        out[r.key] = dict(
            plan=dict(need=base["calls"]),
            arms={arm: dict(action=a) for arm, a in zip(STRATEGIES, actions, strict=True)},
        )
    result = {k: totals(rows, out, k) for k in STRATEGIES}
    for k, z in result.items():
        if state in BLOCKED and k in ("host", "combined"):
            z["calls"] = 0
        z["missed_proposals"] = z["positive"] - z["correct"]
        require(
            z["n"]
            == sum(z[key] for key in ("correct", "wrong", "asked", "other_asks", "review", "stop")),
            "unaccounted action",
        )
    return result


def build(live, plan, parts):
    require(
        live["plan"] == sha(PLAN) and live["runs"] and not live["interruptions"],
        "wrong trial or interrupted",
    )
    for run in live["runs"].values():
        runtime(run)
    records = live["records"]
    require(set(records) == set(plan["lengths"]), "coverage")
    agent = HistoryAgent()
    items = {}
    splits = {}
    errors = []
    questions = 0
    for name, rows in parts.items():
        for r in rows:
            rec = records[r.key]
            n = plan["lengths"][r.key]
            replay(agent.aligned, agent.reader, r, rec, n, ARMS)
            states = {s: observe(agent, r, rec, n, s) for s in STATES}
            first = states["fresh"]["decision"]
            require(
                all(first == states[s]["decision"] for s in ("unrelated", "closed")), "interference"
            )
            flows = []
            if first["action"] == "ask":
                questions += 1
                flows = [
                    exercise(agent, r, rec, n, s)
                    for s in ("open", "paid", "reject", "revoke", "approve")
                ]
            if (r.gold and first["action"] not in ("propose", "ask")) or (
                not r.gold and first["action"] in ("propose", "ask")
            ):
                errors.append(r.key)
            items[r.key] = dict(states=states, flows=flows)
        splits[name] = dict(
            states={s: summary(rows, items, s) for s in STATES},
            languages={
                lang: summary([r for r in rows if r.lang == lang], items, "fresh")
                for lang in sorted({r.lang for r in rows})
            },
            alignment_ms=latency([records[r.key]["ms"] for r in rows]),
        )

    def get(key, arm="combined"):
        return splits[key]["states"]["fresh"][arm]

    def kept(key, metric):
        return get(key)[metric] >= get(key, "alignment")[metric] * plan["goals"]["retention"]

    gates = dict(
        fewer_questions=get("status")["other_asks"] < get("status", "alignment")["other_asks"],
        external=all(
            get(k)["other_asks"] <= get(k, "alignment")["other_asks"] for k in ("external", "raw")
        ),
        retain=all(kept(k, m) for k in ("new", "direct") for m in ("correct", "asked")),
        no_false_proposal=not any(get(k)["wrong"] for k in splits),
        no_withdraw_question=get("withdraw")["withdraw_asks"] == 0,
        history=all(
            v["states"][s]["combined"]["calls"] == 0
            and v["states"][s]["combined"]["review"] == len(parts[k])
            for k, v in splits.items()
            for s in BLOCKED
        ),
        limit=all(r["calls"] <= 1 and r["tokens"] <= 128 for r in records.values()),
    )
    report = dict(
        plan=sha(PLAN),
        trial=sha(TRIAL),
        count=len(items),
        states=len(items) * len(STATES),
        questions=questions,
        flows=questions * 5,
        calls=sum(r["calls"] for r in records.values()),
        gates=gates,
        groups=splits,
        errors=errors,
        alignment_ms=latency([r["ms"] for r in records.values()]),
    )
    return report, dict(report=digest(report), items=items)


def verify(*, write=False, report=REPORT, host=HOST):
    plan = verify_plan()
    result, archive = build(unpack(TRIAL), plan, groups())
    if write:
        require(not host.exists() and not report.exists(), "new paths required")
        compress(host, archive)
        save(report, result)
    require(
        digest(unpack(host)) == digest(archive) and digest(read(report)) == digest(result),
        "history evidence",
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--host", type=Path, default=HOST)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    report = verify(write=a.save, host=a.host, report=a.report)
    print({k: v for k, v in report.items() if k not in ("groups", "errors")})
    for name, group in report["groups"].items():
        print(name, group["states"]["fresh"]["combined"])
