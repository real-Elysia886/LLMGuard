"""Semantic proposals are read-only. Only the host can issue a single fixed clarification."""

from __future__ import annotations

import sqlite3

from llmguard.utterance import candidate, mask, normalize
from scripts.refund_alignment import before
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_grounding_fit import MODEL, load_heads
from scripts.refund_grounding_rules import Catalog, inspect_scope
from scripts.refund_handoff import Origin
from scripts.refund_reconsider import Reconsider
from scripts.refund_shift_eval import require

UNCERTAIN = ("second_role_uncertain", "role_uncertain", "second_intent_uncertain")


def uncertain(d):
    return d["action"] == "review" and d["reason"] in UNCERTAIN


def decision(old, scope, opinion):
    if scope["hold"]:
        return dict(action="review", reason=scope["hold"])
    if not scope["context"]:
        return old
    if uncertain(old):
        if opinion["passed"]:
            return dict(action="ask", reason="single_request")
        return dict(action="review", reason="uncertain_request")
    if old["action"] == "ask" and opinion["margin"] < 0.12:
        return dict(action="review", reason="competing_intent")
    return old


class Grounded:
    """Trusted catalog adapter, one complete encoder read and no new route to a proposal."""

    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None, model=None):
        require(catalog is None or type(catalog) is Catalog, "untrusted catalog")
        self._catalog = catalog if catalog is not None else Catalog(())
        self.base = Reconsider(origin)
        obj = read(MODEL) if model is None else model
        self.heads = load_heads(obj)
        self.selected = obj["selected"]

    @property
    def origin(self):
        return self.base.origin

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        calls = tokens = 0
        vector = None

        def close(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        def capture(ids):
            nonlocal calls, tokens, vector
            require(not calls and 1 <= len(ids) <= 128 and ids[-1] == 151643, "unbound inference")
            calls, tokens = 1, len(ids)
            v = infer(ids)
            vector = tuple(v) if type(v) is list else v
            return vector

        try:
            blocked, why, start = db.inspect(tid)
        except (sqlite3.Error, ValueError):
            return close("history_unavailable")
        if blocked:
            return close(why, blocked)
        if self.origin is not Origin.CUSTOMER:
            return close("unverified_channel", "review")
        state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
        ticket = state.ticket
        try:
            d = self.base.observe(
                db, tid, message, tokenize, capture if infer is not None else None
            )
            require((d["calls"], d["tokens"]) == (calls, tokens), "inference accounting")
            if d["action"] not in ("ask", "propose") and not uncertain(d):
                return d
            proposal = candidate(message).proposal
            if not (
                proposal
                and proposal.tool == "refund"
                and proposal.order_id == ticket.order_id
                and proposal.amount_cents == ticket.authorized_cents
                and proposal.amount_cents <= state.order.available
            ):
                return close("unbound_request")
            item = self._catalog.find(ticket.order_id)
            scope = inspect_scope(message, item)
            old = {k: d[k] for k in ("action", "reason")}
            lead = before(mask(normalize(message)))
            require(scope["context"] == bool(lead), "ambiguous context")
            if uncertain(d):
                require(
                    lead
                    and d["gate"] == "scored"
                    and d["arms"]["rules"]["action"] == "ask"
                    and calls == 1,
                    "outside recovery path",
                )
            scores = {}
            if lead and not scope["hold"]:
                require(
                    vector is not None and calls == 1 and old["action"] != "propose",
                    "positive context",
                )
                scores = {k: h.score(lead, item, vector) for k, h in self.heads.items()}
            final = decision(old, scope, scores.get(self.selected))
            require(final["action"] != "propose" or final == old, "new proposal")
            d["grounding"] = dict(initial=old, scope=scope, heads=scores, selected=self.selected)
            d.update(final)
            if final["action"] not in ("ask", "propose"):
                return d
        except ERRORS:
            return close("model_failure", "review")
        try:
            blocked, _, end = db.inspect(tid)
            if blocked or start != end:
                return close("order_changed")
            if ask and d["action"] == "ask":
                db.ask(ticket, "intent")
                d["question"] = "intent"
        except (sqlite3.Error, ValueError):
            return close("order_changed")
        return d
