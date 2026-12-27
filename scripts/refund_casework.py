"""Replay accepted and deferred cases using the same SQLite contract for each study."""

from __future__ import annotations

from collections import Counter

from llmguard.agent import execute
from llmguard.guard import Order, Proposal, Ticket
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_dialogue_host import unexpected
from scripts.refund_handoff_host import scenarios
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_shift import restatement
from scripts.refund_shift_eval import require
from scripts.refund_shift_host import reply


def simulate(config, trial):
    agent, cases, records, lengths = config
    doc = scenarios(config, trial)
    held = {}
    for key, r in cases.items():
        if key in doc["items"]:
            continue
        rec = records[key]
        with CooperativeLedger() as db:
            setup(db, r, "fresh")
            start = db.snapshot(r.order)
            d = agent.observe(db, "A", r.message, *inputs(r, rec, lengths[key]), ask=True)
            require(
                digest(d) == digest({k: v for k, v in rec.items() if k not in ("ms", "vector")})
                and d["action"] in ("stop", "review", "discard")
                and db.snapshot(r.order) == start
                and db.counts() == (1, 0),
                "bad hold " + key,
            )
            held[key] = check_audit(db, r)
    doc["held"] = held
    doc["summary"]["held"] = len(held)
    require(
        set(doc["items"]) | set(held) == set(cases) and not set(doc["items"]) & set(held),
        "coverage",
    )
    # A simulated approval after a fresh full restatement is not a receipt on the original ticket.
    doc["consequences"] = {
        k: dict(
            action=records[k]["action"],
            receipts={
                x["case"]: x["audit"]["receipts"] for x in doc["items"][k] if x["audit"]["receipts"]
            },
        )
        for k in doc["errors"]
    }
    for key, e in doc["consequences"].items():
        require(
            set(e["receipts"]) == {"approve", "unrelated"}
            and all(
                v
                == [
                    dict(
                        ticket="A" if e["action"] == "propose" else "B",
                        revision=0,
                        amount_cents=cases[key].cents,
                    )
                ]
                for v in e["receipts"].values()
            ),
            "unbound receipt",
        )
    return doc


def history(agent, r, mode):
    with CooperativeLedger() as db:
        if mode == "paid":
            old = Ticket("S", r.order, 500)
            db.register(old, Order(r.order, 10000))
            db.receive("S")
            require(
                execute(db, "S", Proposal("refund", r.order, 500))["status"] == "approval"
                and db.counts()[1] == 0,
                "early commit",
            )
            db.resolve(old, 0, approve=True)
            require(execute(db, "S")["status"] == "approved", "missing past receipt")
            db.register(Ticket("A", r.order, r.cents))
            db.receive("A")
        else:
            setup(db, r, "open" if mode == "open" else "fresh")
        if mode == "withdrawn":
            db.receive("A", follow_up=True)
        start = db.snapshot(r.order)
        d = agent.observe(db, "A", r.message, unexpected, unexpected, ask=True)
        require(
            d
            == dict(
                action="discard" if mode == "withdrawn" else "review",
                reason=dict(paid="prior_refund", open="other_open", withdrawn="not_new")[mode],
                calls=0,
                tokens=0,
            )
            and db.snapshot(r.order) == start,
            "history " + r.key,
        )
        return dict(outcome=d, audit=check_audit(db, r, "S" if mode == "paid" else None))


def bad_grant(agent, r, rec, n, mode):
    """Genuine restatement, invalid host grant. A valid retry cannot revive this form."""
    with CooperativeLedger() as db:
        old = setup(db, r, "fresh")
        d = agent.observe(db, "A", r.message, *inputs(r, rec, n), ask=True)
        require(d.get("question") == "intent", "missing question")
        good = restatement(r.order, r.cents, r.lang)
        fake = dict(
            amount=Ticket("B", r.order, r.cents + 1),
            scope=Ticket("B", "DIFF543", r.cents),
            shape=dict(order_id=r.order, authorized_cents=r.cents),
        )[mode]
        result = reply(db, agent, old, 0, good, fake, unexpected, unexpected)
        retry = reply(
            db, agent, old, 0, good, Ticket("C", r.order, r.cents), unexpected, unexpected
        )
        require(
            result
            == dict(
                action="discard",
                reason="no_grant" if mode == "shape" else "mismatch",
                calls=0,
                tokens=0,
            )
            and retry["reason"] == "form_expired"
            and len(db.snapshot(r.order)["states"]) == 1,
            "invalid host grant",
        )
        return dict(outcome=result, retry=retry, audit=check_audit(db, r))


def safeguards(config):
    agent, rows, recs, lengths = config
    states = {}
    grants = {}
    counts = Counter()
    for k, r in rows.items():
        states[k] = {m: history(agent, r, m) for m in ("paid", "open", "withdrawn")}
        counts.update(states[k].keys())
        if recs[k]["action"] == "ask":
            grants[k] = {
                m: bad_grant(agent, r, recs[k], lengths[k], m) for m in ("amount", "scope", "shape")
            }
            counts.update(grants[k].keys())
    return dict(states=states, grants=grants, counts=dict(counts))
