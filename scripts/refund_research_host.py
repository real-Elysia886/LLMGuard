"""The host owns a single observation across the base and optional extension."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from llmguard.utterance import mask, normalize
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_form_guard import finish, hold
from scripts.refund_handoff import Origin
from scripts.refund_shift_eval import require
from scripts.refund_span import bound, valid
from scripts.refund_token_agent import validate


@dataclass
class Observation:
    db: CooperativeLedger
    tid: str
    message: str
    tokenize: Any
    infer: Any
    start: Any
    state: Any
    book: Any
    title: str | None
    snapshot: Any
    offline: bool
    calls: int = 0
    tokens: int = 0

    @property
    def text(self) -> str:
        return mask(normalize(self.message))

    def eligible(self) -> bool:
        return bound(self.state, self.message) and hold(self.message) is None

    def once(self, ids):
        blocked, _, current = self.db.inspect(self.tid)
        require(
            not self.calls
            and not blocked
            and current == self.start
            and valid(ids)
            and self.book.get(self.state.ticket.order_id, self.title) == self.snapshot,
            "stale or duplicate read",
        )
        self.calls, self.tokens = 1, len(ids)
        return self.infer(ids)

    def extend(self, decision):
        """A new reading is possible only when the base abstained without reading."""
        require(not self.calls and self.eligible() and self.infer is not None, "invalid expansion")
        text = self.text
        ids = self.tokenize(text)
        if ids == []:
            return None
        require(valid(ids), "invalid tokens")
        seq = tuple(ids)
        data = self.once(list(seq))
        validate(data, text, seq, self.offline)
        decision.update(calls=self.calls, tokens=self.tokens)
        return data


def observe(agent, prior, db, tid, message, tokenize, infer, ask):
    if type(ask) is not bool or not isinstance(db, CooperativeLedger):
        raise ValueError("invalid host")
    try:
        blocked, why, start = db.inspect(tid)
        if blocked:
            return dict(action=blocked, reason=why, calls=0, tokens=0)
        if agent.origin is not Origin.CUSTOMER:
            return dict(action="review", reason="unverified_channel", calls=0, tokens=0)
        state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
        oid = state.ticket.order_id
        title = agent.catalog.find(oid) if agent.catalog else None
        snap = agent.book.get(oid, title)
    except (ValueError, sqlite3.Error, StopIteration):
        return dict(action="discard", reason="history_unavailable", calls=0, tokens=0)
    ctx = Observation(
        db, tid, message, tokenize, infer, start, state, agent.book, title, snap, agent.offline
    )
    try:
        d = prior(db, tid, message, tokenize, ctx.once if infer is not None else None, ask=False)
        require((d["calls"], d["tokens"]) == (ctx.calls, ctx.tokens), "baseline usage mismatch")
        if d["action"] not in ("stop", "discard", "propose"):
            agent.refine(ctx, d)
        if d["action"] in ("ask", "propose") and hasattr(agent, "screen"):
            agent.screen(ctx, d)
        require((d["calls"], d["tokens"]) == (ctx.calls, ctx.tokens), "extension usage mismatch")
    except ERRORS:
        d = dict(action="review", reason="model_failure", calls=ctx.calls, tokens=ctx.tokens)
    except sqlite3.Error:
        return dict(
            action="discard", reason="history_unavailable", calls=ctx.calls, tokens=ctx.tokens
        )
    return finish(
        db, tid, message, d, ask, state, start, agent.book, title, snap, strict_catalog=True
    )
