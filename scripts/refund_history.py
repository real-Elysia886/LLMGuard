"""Opt-in, order-aware host. No model output can issue a grant, approve or pay."""

from __future__ import annotations

import sqlite3

from llmguard.ledger import Ledger
from llmguard.utterance import mask, normalize
from scripts.refund_alignment import AlignmentAgent, before
from scripts.refund_eval import read
from scripts.refund_history_fit import MODEL, model
from scripts.refund_shift_transfer import BINARY
from scripts.refund_transfer import Readouts


class HistoryLedger(Ledger):
    """Recheck siblings inside the original transaction; a failure rolls the write back.

    Only the experimental host uses this subclass. No schema or permanent trigger
    is installed. The ledger calls _record after updating the grant but before
    recording the event or committing. During reissue the successor already exists.
    """

    def _record(self, old, tool, decision, action):
        if action.get("host") in ("ask", "reissue"):
            allowed = action.get("next_ticket", old.ticket.ticket_id)
            if (
                not self._db.in_transaction
                or old.order.returned_cents
                or self._db.execute(
                    "SELECT 1 FROM grants WHERE oid=? AND tid<>? AND closed=0 LIMIT 1",
                    (old.ticket.order_id, allowed),
                ).fetchone()
            ):
                raise ValueError("another refund may already exist")
        return super()._record(old, tool, decision, action)


def situation(db, tid):
    """Ticket status and all *same-order* grants/events come from a single snapshot."""
    ticket = db.state(tid).ticket
    snap = db.snapshot(ticket.order_id)
    state = next(s for s in snap["states"] if s.ticket == ticket)
    events = [e for e in snap["events"] if e[1] == tid]
    if (
        state.closed
        or state.committed
        or state.pending is not None
        or state.approved is not None
        or not state.require_review
        or len(events) != 1
        or events[0][4] != "received"
    ):
        return "discard", "not_new", snap
    if state.order.returned_cents or snap["receipts"]:
        return "review", "prior_refund", snap
    if any(s.ticket != ticket and not s.closed and not s.committed for s in snap["states"]):
        return "review", "other_open", snap
    return None, None, snap


class HistoryAgent:
    def __init__(self, *, head=None, router=None, reader=None):
        self.aligned = router or AlignmentAgent()
        self.reader = reader or Readouts(read(BINARY)["head"])
        self.veto = head or model(read(MODEL))

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        """infer(ids) returns the full embedding only. A result is never executable."""
        if type(ask) is not bool or not isinstance(db, HistoryLedger):
            raise ValueError("history host required")

        def early(action, reason):
            return dict(action=action, reason=reason, calls=0, tokens=0)

        try:
            action, reason, initial = situation(db, tid)
            if action:
                return early(action, reason)
            ticket = db.state(tid).ticket
        except (ValueError, sqlite3.Error):
            return early("discard", "history_unavailable")
        if type(message) is not str or not message.strip() or len(message) > 1024:
            return early("review", "input_limit")
        value = None

        def score(ids):
            nonlocal value
            vector = infer(ids)
            out = self.reader(vector)
            lead = before(mask(normalize(message)))
            if lead:
                value = self.veto.score(lead, vector)
            return out

        try:
            result = self.aligned.observe(
                db, tid, message, tokenize, score if infer is not None else None
            )
        except (ValueError, TypeError, ArithmeticError):
            return early("review", "invalid_input")
        except sqlite3.Error:
            return early("discard", "history_unavailable")
        final = dict(
            action=result["action"],
            reason=result["reason"],
            calls=result["calls"],
            tokens=result["tokens"],
            status_score=value,
            baseline=result["action"],
        )
        if value is not None and value >= self.veto.cut and result["action"] in ("ask", "propose"):
            final.update(action="review", reason="possible_prior_refund")
        try:
            _, _, end = situation(db, tid)
            if initial != end:
                return dict(final, action="discard", reason="order_changed")
            if ask and final["action"] == "ask":
                db.ask(ticket, "intent")
                final["question"] = "intent"
        except (ValueError, sqlite3.Error):
            return dict(final, action="discard", reason="order_changed")
        return final
