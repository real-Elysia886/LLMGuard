"""One Q8 observation, an explicit scope check and at most one host-owned restatement."""

from __future__ import annotations

import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_alignment import before
from scripts.refund_contrast_features import signals
from scripts.refund_contrast_fit import MODEL, channel_for, load, supported
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_grounding import Grounded
from scripts.refund_handoff import Origin
from scripts.refund_shift_eval import require


def choose(initial, support, score):
    if not support:
        return dict(action="review", reason="evidence_conflict")
    if not score["passed"]:
        return dict(action="review", reason="possible_interference")
    if initial["action"] == "ask":
        return initial
    return dict(action="ask", reason="isolated_request")


class Contrast:
    """A probe can recommend asking about intent. It never creates a proposal."""

    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None, model=None):
        self.base = Grounded(origin, catalog=catalog)
        self.catalog = catalog
        obj = read(MODEL) if model is None else model
        self.heads = load(obj)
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

        def capture(ids):
            nonlocal vector, calls, tokens
            require(not calls and 1 <= len(ids) <= 128 and ids[-1] == 151643, "incomplete input")
            calls, tokens = 1, len(ids)
            v = infer(ids)
            vector = tuple(v) if type(v) is list else v
            return vector

        try:
            block, reason, start = db.inspect(tid)
        except (sqlite3.Error, ValueError):
            return end("history_unavailable")
        if block:
            return end(reason, block)
        if self.origin is not Origin.CUSTOMER:
            return end("unverified_channel", "review")
        try:
            ticket = next(s.ticket for s in start["states"] if s.ticket.ticket_id == tid)
            d = self.base.observe(
                db, tid, message, tokenize, capture if infer is not None else None
            )
            require((calls, tokens) == (d["calls"], d["tokens"]), "accounting")
            g = d.get("grounding")
            if g and g["heads"]:
                require(
                    d["action"] in ("ask", "review")
                    and calls == 1
                    and vector is not None
                    and not g["scope"]["hold"]
                    and g["scope"]["context"]
                    and d["gate"] == "scored"
                    and d["arms"]["rules"]["action"] == "ask",
                    "invalid override",
                )
                lead = before(mask(normalize(message)))
                item = self.catalog.find(ticket.order_id) if self.catalog is not None else None
                self.resolve(d, lead, item, vector)
            if d["action"] not in ("ask", "propose"):
                return d
        except ERRORS:
            return end("model_failure", "review")
        try:
            blocked, _, after = db.inspect(tid)
            if blocked or after != start:
                return end("order_changed")
            if ask and d["action"] == "ask":
                db.ask(ticket, "intent")
                d["question"] = "intent"
        except (ValueError, sqlite3.Error):
            return end("order_changed")
        return d

    def resolve(self, d, lead, item, vector):
        channel = channel_for(lead, item)
        x = signals(lead, item)
        scores = {k: h.score(x, vector, channel) for k, h in self.heads.items()}
        agree = supported(d["grounding"]["heads"], channel)
        old = {k: d[k] for k in ("action", "reason")}
        d["contrast"] = dict(
            initial=old,
            channel=channel,
            support=agree,
            scores=scores,
            selected=self.selected,
        )
        d.update(choose(old, agree, scores[self.selected]))
