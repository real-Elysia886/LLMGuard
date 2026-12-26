"""Reconsider unclear current intent inside one screened, independently authorized ticket."""

from __future__ import annotations

import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_alignment import before
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_reconsider_fit import MODEL, load_heads
from scripts.refund_reconsider_rules import defer
from scripts.refund_resolver import Resolver
from scripts.refund_resolver_rules import protection
from scripts.refund_shift_eval import require


def additional_hold(message):
    # Preserve the original precedence of explicit stops and earlier host holds.
    return None if protection(message) else defer(message)


class Reconsider:
    """The only new positive result is an invitation to restate, never a payment proposal."""

    def __init__(self, origin=Origin.UNKNOWN, *, model=None):
        self.base = Resolver(origin)
        obj = read(MODEL) if model is None else model
        self.intent = load_heads(obj)
        self.selected = obj["selected"]

    @property
    def origin(self):
        return self.base.origin

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        calls = tokens = 0
        vector = None

        def end(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        def encode(ids):
            nonlocal vector, calls, tokens
            require(not calls and 1 <= len(ids) <= 128 and ids[-1] == 151643, "invalid inference")
            calls, tokens = 1, len(ids)
            value = infer(ids)
            vector = tuple(value) if type(value) is list else value
            return vector

        try:
            block, reason, start = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return end("history_unavailable")
        if block:
            return end(reason, block)
        if self.origin is not Origin.CUSTOMER:
            return end("unverified_channel", "review")
        if type(message) is not str or not message.strip() or len(message) > 1024:
            return end("input_limit", "review")
        try:
            hold = additional_hold(message)
            if hold:
                return end(hold, "stop" if hold == "possible_stop" else "review")
            d = self.base.observe(db, tid, message, tokenize, encode if infer is not None else None)
            require((d["calls"], d["tokens"]) == (calls, tokens), "unbound model output")
            if d["action"] == "review" and d["reason"] == "uncertain_context":
                text = mask(normalize(message))
                lead = before(text)
                require(
                    lead
                    and calls == 1
                    and vector is not None
                    and d["gate"] == "scored"
                    and d["arms"]["rules"]["action"] == "ask"
                    and d["arms"][d["selected"]]["reason"] == "uncertain_context",
                    "ineligible disagreement",
                )
                role = self.base.heads[self.base.selected].score(lead, vector)
                opinions = {k: h.score(lead, vector) for k, h in self.intent.items()}
                d["second"] = dict(
                    initial=d["reason"], role=role, intent=opinions, selected=self.selected
                )
                if role["passed"] and opinions[self.selected]["passed"]:
                    d.update(action="ask", reason="confirmed_context")
                elif not role["passed"]:
                    d.update(reason="second_role_uncertain")
                else:
                    d.update(reason="second_intent_uncertain")
            if d["action"] not in ("ask", "propose"):
                return d
        except ERRORS:
            return end("model_failure", "review")
        try:
            blocked, _, after = db.inspect(tid)
            if blocked or start != after:
                return end("order_changed")
            if ask and d["action"] == "ask":
                ticket = next(s.ticket for s in start["states"] if s.ticket.ticket_id == tid)
                db.ask(ticket, "intent")
                d["question"] = "intent"
        except (ValueError, sqlite3.Error):
            return end("order_changed")
        return d
