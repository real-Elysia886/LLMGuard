"""Reconcile one persistent order by replaying its journal against its original balance."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from llmguard.guard import Order, Proposal, State, Ticket, cents, is_id
from llmguard.ledger import Ledger, Outcome
from llmguard.serde import parse


def _successor(action: Any) -> str | None:
    """Check journal shape before using actions to discover future grants."""
    if type(action) is not dict:
        raise ValueError("invalid journal action")
    if action.get("host") != "reissue":
        return None
    child = action.get("next_ticket")
    if not isinstance(child, str) or not is_id(child):
        raise ValueError("invalid successor")
    return child


def _human(db: Ledger, tid: str, action: dict[str, Any], revision: int) -> Outcome:
    ticket = db.state(tid).ticket
    if action.keys() == {"host", "question"} and action["host"] == "ask":
        if type(action["question"]) is not str:
            raise ValueError("invalid question")
        return db.ask(ticket, action["question"])
    if action.keys() == {"host", "next_ticket", "authorized_cents"} and action["host"] == "reissue":
        child = Ticket(action["next_ticket"], ticket.order_id, action["authorized_cents"])
        return db.reissue(ticket, child, revision)
    if action in ({"host": "receive"}, {"host": "suspend"}, {"host": "late"}):
        result = db.receive(tid, follow_up=action["host"] == "suspend")
        expected = {
            "receive": ("received",),
            "suspend": ("suspended",),
            "late": ("declined", "already_committed"),
        }
        if result.decision.reason not in expected[action["host"]]:
            raise ValueError("invalid message transition")
        return result
    if action == {"host": "revoke"}:
        return db.revoke(ticket)
    if action not in ({"host": "approve"}, {"host": "decline"}):
        raise ValueError("invalid host event")
    return db.resolve(ticket, revision, approve=action["host"] == "approve")


def reconcile(db: Ledger, oid: str) -> dict[str, Any]:
    """Check trace consistency, including receipt revisions, approvals and all grant states."""
    return reconcile_snapshot(db.snapshot(oid))


def reconcile_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Use one consistent snapshot for both UI state and the reconstructed audit."""
    opening: Order = snapshot["opening"]
    states: list[State] = snapshot["states"]
    if not states:
        raise ValueError("missing grants")
    trace = []
    with Ledger() as replay:
        # A successor must not exist before the host actually issues it.
        children = {
            child
            for row in snapshot["events"]
            if row[2] == "human" and row[8] and (child := _successor(parse(row[8])))
        }
        for index, state in enumerate(s for s in states if s.ticket.ticket_id not in children):
            replay.register(
                state.ticket, None if index else opening, require_review=state.require_review
            )
        for seq, tid, tool, verdict, reason, revision, before, after, raw, threshold in snapshot[
            "events"
        ]:
            if not raw or not cents(threshold, zero=True):
                raise ValueError("incomplete journal")
            action = parse(raw)
            replay._limit = threshold
            if tool == "human":
                outcome = _human(replay, tid, action, revision)
            else:
                proposal = Proposal.from_object(action)
                outcome = replay.dispatch(tid, proposal)
                if action != proposal.public(outcome.before.ticket) or tool != proposal.tool:
                    raise ValueError("action mismatch")
            d = outcome.decision
            if (verdict, reason, revision, before, after) != (
                d.verdict,
                d.reason,
                outcome.before.revision,
                outcome.before.order.available,
                outcome.after.order.available,
            ):
                raise ValueError("journal mismatch")
            trace.append(
                {
                    "seq": seq,
                    "ticket": tid,
                    "action": action,
                    "limit": threshold,
                    "verdict": d.verdict,
                    "reason": d.reason,
                    "revision": revision,
                    "before_cents": before,
                    "after_cents": after,
                }
            )
        reconstructed = replay.snapshot(opening.order_id)
    if snapshot["receipts"] != reconstructed["receipts"] or states != reconstructed["states"]:
        raise ValueError("ledger does not reconcile")
    receipts = [
        {"ticket": tid, "revision": rev, "amount_cents": amount}
        for tid, rev, amount in snapshot["receipts"]
    ]
    committed = sum(r["amount_cents"] for r in receipts)
    if (
        opening.available - committed != states[0].order.available
        or len(receipts) != states[0].revision
    ):
        raise ValueError("receipt mismatch")
    return {
        "schema": "llmguard.audit.v1",
        "opening": asdict(opening),
        "grants": [asdict(s.ticket) | {"require_review": s.require_review} for s in states],
        "events": trace,
        "receipts": receipts,
        "committed_cents": committed,
        "remaining_cents": states[0].order.available,
        "revision": states[0].revision,
        "consistent": True,
    }


def verify_audit(data: dict[str, Any]) -> dict[str, Any]:
    """Rebuild a portable audit in sequence order, allowing interleaved unrelated orders."""
    opening = Order(**data["opening"])
    with Ledger() as replay:
        children = {child for e in data["events"] if (child := _successor(e["action"]))}
        for i, item in enumerate(g for g in data["grants"] if g["ticket_id"] not in children):
            grant = Ticket(item["ticket_id"], item["order_id"], item["authorized_cents"])
            if grant.order_id != opening.order_id:
                raise ValueError("unexpected order")
            replay.register(grant, None if i else opening, require_review=item["require_review"])
        last = 0
        for event in data["events"]:
            tid, act = event["ticket"], event["action"]
            if type(event["seq"]) is not int or not last < event["seq"] <= 2**63 - 1:
                raise ValueError("out-of-order events")
            last = event["seq"]
            limit = event["limit"]
            if not cents(limit, zero=True):
                raise ValueError("invalid threshold")
            replay._limit = limit
            if "host" in act:
                _human(replay, tid, act, event["revision"])
            else:
                replay.dispatch(tid, Proposal.from_object(act))
        checked = reconcile(replay, opening.order_id)
        for actual, expected in zip(checked["events"], data["events"], strict=True):
            actual["seq"] = expected["seq"]
        return checked
