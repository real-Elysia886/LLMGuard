"""Read-only routing on a host-owned snapshot. Optional persistence is limited to one intent form."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from llmguard.utterance import mask, normalize
from scripts.refund_components import Components
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_span import bound, valid
from scripts.refund_span_fit import good_vector
from scripts.refund_token_fit import MODEL
from scripts.refund_token_model import Model
from scripts.refund_token_runtime import HALF, Read, checked_offsets, decode, span_ids
from scripts.refund_token_scope import candidate, crossing, region


@dataclass(frozen=True)
class Stored:
    """Offline only. Missing positions cannot be used for a different decision."""

    text: str
    ids: tuple
    offsets: tuple
    last: tuple
    saved: dict | None
    seal: str = ""

    def verify(self):
        require(
            self.seal == digest([self.text, self.ids, self.offsets, self.last, self.saved]),
            "detached archive read",
        )

    def evidence(self, start, end):
        self.verify()
        ev = self.saved
        require(
            type(ev) is dict
            and set(ev) == {"span", "index", "binding", "hidden"}
            and tuple(ev["span"]) == (start, end)
            and tuple(ev["index"]) == span_ids(self.offsets, start, end)
            and all(type(i) is int for i in ev["index"])
            and len(ev["index"]) == len(ev["hidden"])
            and ev["binding"] == digest([self.text, self.ids, self.offsets, start, end, self.last]),
            "evidence mismatch",
        )
        for value in ev["hidden"]:
            decode(value, HALF)
        return dict(ev, ids=self.ids, offsets=self.offsets)


def validate(data, text, ids, offline):
    require(
        (type(data) is Read or offline and type(data) is Stored)
        and data.text == text
        and type(data.ids) is tuple
        and type(data.offsets) is tuple
        and all(type(pair) is tuple for pair in data.offsets)
        and data.ids == ids
        and good_vector(data.last),
        "unbound response",
    )
    checked_offsets(text, list(data.ids), data.offsets)
    data.verify()
    if type(data) is Read:
        for code in data.body:
            decode(code, HALF)
    return data.last


def check_scope(model, table, scope, text, data):
    if scope["hold"]:
        return dict(scope=scope, reason=scope["hold"])
    a, b = scope["start"], scope["end"]
    ev = data.evidence(a, b)
    slim = {k: v for k, v in ev.items() if k not in ("offsets", "ids")}
    if crossing(text, data.offsets, ev["index"], a, b):
        return dict(scope=scope, evidence=slim, reason="token_boundary")
    vote = model.judge(scope, text, data.last, ev, table)
    return dict(scope=scope, evidence=slim, prediction=vote, reason=vote["reason"])


class Tokens:
    def __init__(
        self, origin=Origin.UNKNOWN, *, catalog=None, book=None, model=None, offline=False
    ):
        self.base = Components(origin, catalog=catalog, book=book)
        self.catalog = self.base.catalog
        self.book = self.base.book
        self.origin = self.base.origin
        self.table = self.base.base.base.table
        self.model = model if model is not None else Model(read(MODEL))
        require(type(self.model) is Model and type(offline) is bool, "invalid model")
        self.offline = offline

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        ids = data = None
        calls = tokens = 0

        def closed(why, action="discard"):
            return dict(action=action, reason=why, calls=calls, tokens=tokens)

        try:
            blocked, why, start = db.inspect(tid)
            if blocked:
                return closed(why, blocked)
            if self.origin is not Origin.CUSTOMER:
                return closed("unverified_channel", "review")
            state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
            ticket = state.ticket
            oid = ticket.order_id
            title = self.catalog.find(oid) if self.catalog else None
            snapshot = self.book.get(oid, title)
        except (ValueError, sqlite3.Error, StopIteration):
            return closed("history_unavailable")

        def encode(text):
            nonlocal ids
            require(
                text == mask(normalize(message))
                and 0 < len(text) <= 360
                and text.count("[id]") == text.count("[sum]") == 1
                and not any(c.isdecimal() for c in text),
                "masked input",
            )
            if ids is None:
                seq = tokenize(text)
                require(type(seq) is list and (not seq or valid(seq)), "bad sequence")
                ids = tuple(seq)
            return list(ids)

        def capture(seq):
            nonlocal calls, tokens, data
            block, _, current = db.inspect(tid)
            require(
                not calls
                and valid(seq)
                and tuple(seq) == ids
                and not block
                and current == start
                and self.book.get(oid, title) == snapshot,
                "stale inference",
            )
            calls, tokens = 1, len(seq)
            data = infer(seq)
            return validate(data, mask(normalize(message)), ids, self.offline)

        try:
            d = self.base.observe(db, tid, message, encode, capture if infer is not None else None)
            require((calls, tokens) == (d["calls"], d["tokens"]), "unexpected call")
            if candidate(d):
                require(bound(state, message), "unbound request")
                scope = region(message, title, snapshot, self.table)
                text = mask(normalize(message))
                if not scope["hold"] and not calls:
                    if infer is None:
                        scope["hold"] = "unavailable"
                    elif not (seq := encode(text)):
                        scope["hold"] = "token_limit"
                    else:
                        capture(seq)
                note = check_scope(self.model, self.table, scope, text, data)
                note["initial"] = {k: d[k] for k in ("action", "reason", "calls", "tokens")}
                d.update(
                    position=note,
                    action="review" if note["reason"] else "ask",
                    reason=note["reason"] or "current_defect",
                    calls=calls,
                    tokens=tokens,
                )
            if data is not None and d["reason"] != "model_failure":
                d["sequence"] = dict(
                    ids=data.ids,
                    offsets=data.offsets,
                    binding=digest([data.text, data.ids, data.offsets, data.last]),
                )
        except ERRORS:
            d = closed("model_failure", "review")
        except sqlite3.Error:
            return closed("history_unavailable")

        try:
            with self.book.stable(oid, title, snapshot) as same:
                blocked, _, end = db.inspect(tid)
                if blocked or end != start:
                    return closed("order_changed")
                if not same and (
                    calls or d["action"] in ("ask", "propose") or d["reason"] == "model_failure"
                ):
                    return closed("catalog_changed")
                if ask and d["action"] == "ask":
                    db.ask(ticket, "intent")
                    d["question"] = "intent"
                return d
        except (ValueError, sqlite3.Error):
            return closed("order_changed")
