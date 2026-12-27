"""Disambiguate previously parsed complaints using the current service and one shared Q8 read."""

from __future__ import annotations

import sqlite3

from scripts import refund_components_consensus as consensus
from scripts import refund_components_fit as initial
from scripts import refund_components_state as state_model
from scripts.refund_components_assertion import assertion
from scripts.refund_components_book import Book, locate
from scripts.refund_components_fit import LANGS
from scripts.refund_components_gate import CONTEST, predicate
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_shift_eval import require
from scripts.refund_span import Spans, bound
from scripts.refund_span_features import local
from scripts.refund_span_rules import folded, slot_text

METHODS = {"first": initial, "state": state_model, "consensus": consensus, "asserted": consensus}


def eligible(d):
    """Only free-standing complaints already parsed and supported by the previous host."""
    note = d.get("span")
    return bool(
        d["action"] in ("ask", "review")
        and note
        and note.get("band") in LANGS
        and not note["hold"]
        and note.get("scores")
        and d["calls"] == 1
        and (d["action"] == "ask" or d["reason"] == "span_uncertain")
    )


def decide(base, head, snapshot, focus, lang, vector, table):
    """Pure computation. The only new positive action is a fixed request for restatement."""
    match = locate(snapshot, focus, lang)
    reason = match["hold"]
    scores = {}
    # The sentence-only diagnostic has no access to the catalog or the predicate.
    scores["sentence"] = head.heads["sentence"].score((0.0,) * 167, vector, lang)
    details = {}
    if not reason:
        tail = focus[match["predicate"] :]
        if head.strategy == "first":
            if CONTEST.search(tail):
                reason = "competing_predicate"
            x = local(tail, table)
        else:
            reason = {"state": predicate, "consensus": consensus.screen, "asserted": assertion}[
                head.strategy
            ](tail, lang, table)
            x = state_model.features(tail, table)
        scores.update(
            {k: h.score(x, vector, lang) for k, h in head.heads.items() if k != "sentence"}
        )
        if head.strategy in ("consensus", "asserted"):
            band = consensus.risk(tail)
            details.update(polarity=band, screen=reason)
            for k in scores.keys() - {"sentence"}:
                scores[k] = consensus.adjust(scores[k], head.cuts[k, lang, band])
        if not reason and not scores[head.selected]["passed"]:
            reason = "predicate_uncertain"
    return dict(
        initial={k: base[k] for k in ("action", "reason")},
        epoch=snapshot.epoch,
        status=snapshot.status,
        stamp=snapshot.stamp,
        match=match,
        lang=lang,
        selected=head.selected,
        scores=scores,
        **details,
        action="review" if reason else "ask",
        reason=reason or "confirmed_part",
    )


class Components:
    """Pin order-local evidence twice without holding either lock during model execution."""

    def __init__(
        self, origin=Origin.UNKNOWN, *, catalog=None, book=None, model=None, strategy="asserted"
    ):
        self.base = Spans(origin, catalog=catalog)
        self.catalog = catalog
        self.book = book if book is not None else Book()
        require(type(self.book) is Book, "host component book required")
        require(strategy in METHODS, "invalid calibration")
        self.strategy = strategy
        source = METHODS[strategy]
        doc = read(source.MODEL) if model is None else model
        self.heads = source.load(doc)
        self.selected = doc["selected"]
        if strategy in ("consensus", "asserted"):
            self.cuts = {
                (k, lang, band): consensus.threshold(doc, k, lang, band)
                for k in self.heads
                if k != "sentence"
                for lang in LANGS
                for band in ("plain", "unclear")
            }

    @property
    def origin(self):
        return self.base.origin

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        vector = None
        calls = tokens = 0

        def closed(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        try:
            blocked, reason, start = db.inspect(tid)
            if blocked:
                return closed(reason, blocked)
            if self.origin is not Origin.CUSTOMER:
                return closed("unverified_channel", "review")
            state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
            ticket = state.ticket
            oid = ticket.order_id
            title = self.catalog.find(oid) if self.catalog else None
            snapshot = self.book.get(oid, title)
        except (ValueError, sqlite3.Error, StopIteration):
            return closed("history_unavailable")

        def capture(ids):
            nonlocal calls, tokens, vector
            # Tokenization may have taken time. Re-read both sources before consuming CPU.
            blocked, _, latest = db.inspect(tid)
            require(
                not calls
                and not blocked
                and start == latest
                and self.book.get(oid, title) == snapshot,
                "stale context",
            )
            calls, tokens = 1, len(ids)
            value = infer(ids)
            require(type(value) in (tuple, list), "invalid vector type")
            vector = tuple(value)
            return vector

        try:
            d = self.base.observe(
                db, tid, message, tokenize, capture if infer is not None else None
            )
            if d["reason"] != "model_failure":
                require((d["calls"], d["tokens"]) == (calls, tokens), "call accounting")
            else:
                d = closed("model_failure", "review")
            if eligible(d):
                require(vector and bound(state, message), "unbound observation")
                (p,) = [p for p in d["span"]["segments"] if p["role"] == "fault"]
                focus = folded(slot_text(message, title)[0])[p["focus"] : p["end"]]
                note = decide(
                    d, self, snapshot, focus, d["span"]["band"], vector, self.base.base.table
                )
                d.update(component=note, action=note["action"], reason=note["reason"])
        except ERRORS:
            d = closed("model_failure", "review")
        except sqlite3.Error:
            return closed("history_unavailable")

        try:
            with self.book.stable(oid, title, snapshot) as same:
                blocked, _, end = db.inspect(tid)
                if blocked or start != end:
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
