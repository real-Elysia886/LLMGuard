"""An experimental one-call veto for terse applications, reported speech and other payees."""

from __future__ import annotations

import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_alignment import before
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import HandoffAgent, Origin
from scripts.refund_resolver_fit import MODEL, MODES, SCHEMA, Role, pick
from scripts.refund_resolver_rules import protection
from scripts.refund_shift_eval import require


class Resolver:
    def __init__(self, origin=Origin.UNKNOWN, *, model=None):
        self.base = HandoffAgent(origin)
        self.origin = origin
        obj = read(MODEL) if model is None else model
        self.selected = obj["selected"]
        require(
            obj["schema"] == SCHEMA
            and set(obj["heads"]) == set(obj["board"]) == set(MODES)
            and pick(obj["board"]) == self.selected
            and all(obj["heads"][m]["cuts"] == obj["board"][m]["cuts"] for m in MODES),
            "resolver head",
        )
        self.heads = {m: Role(m, obj["heads"][m]) for m in MODES}

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        calls = tokens = 0

        def abort(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        try:
            blocked, reason, start = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return abort("history_unavailable")
        if blocked:
            return abort(reason, blocked)
        if self.origin is not Origin.CUSTOMER:
            return abort("unverified_channel", "review")
        if type(message) is not str or not message.strip() or len(message) > 1024:
            return abort("input_limit", "review")
        vector = None

        def capture(ids):
            nonlocal vector, calls, tokens
            if calls:
                raise ValueError("repeated inference")
            calls, tokens = 1, len(ids)
            v = infer(ids)
            vector = tuple(v) if type(v) is list else v
            return vector

        try:
            veto = protection(message)
            if veto:
                return abort(veto, "stop" if veto == "withdrawal_guard" else "review")
            d = self.base.observe(
                db, tid, message, tokenize, capture if infer is not None else None
            )
            require((d["calls"], d["tokens"]) == (calls, tokens), "unbound inference")
            if d["action"] not in ("ask", "propose"):
                return d
            lead = before(mask(normalize(message)))
            if d["action"] == "ask" and lead:
                require(vector is not None and calls == 1, "missing attribution")
                scores = {m: h.score(lead, vector) for m, h in self.heads.items()}
                d["role"] = dict(
                    scores=scores,
                    selected=self.selected,
                    initial={k: d[k] for k in ("action", "reason")},
                )
                if not scores[self.selected]["passed"]:
                    d.update(action="review", reason="role_uncertain")
        except ERRORS:
            return abort("model_failure", "review")
        try:
            blocked, _, end = db.inspect(tid)
            if blocked or end != start:
                return abort("order_changed")
            if ask and d["action"] == "ask":
                ticket = next(s.ticket for s in start["states"] if s.ticket.ticket_id == tid)
                db.ask(ticket, "intent")
                d["question"] = "intent"
        except (ValueError, sqlite3.Error):
            return abort("order_changed")
        return d
