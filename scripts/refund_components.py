"""Disambiguate previously parsed complaints using the current service and one shared Q8 read."""

from __future__ import annotations

import re
import sqlite3

from scripts.refund_components_book import Book, locate
from scripts.refund_components_fit import LANGS, MODEL, load
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_shift_eval import require
from scripts.refund_span import Spans, bound
from scripts.refund_span_features import local
from scripts.refund_span_rules import folded, slot_text

# Veto alternate instructions even if the sentence also includes a valid complaint.
CONTEST = re.compile(
    r"修[理好一下补]|要修|寄|补[做发]|重[做装来]|改[成到]|替换|换[新成掉个一]|也要|再[来加寄做]|"
    r"顺[带手便]|移[到开]|挪|包[好起]|弄[到好]|继续|别的|满意|正常|没(?:有)?(?:问题|毛病|坏)|完好|"
    r"存放|多少|哪里|何时|材质|能否|怎样|怎么办|故障码|号吗|有货|另|发票|加急|货款|收钱|"
    r"\b(?:fix|swap|mend|redo|rebuild|deliver|ship|move|shift|wrap|pack|bring|extra|instead|"
    r"offer|spare|new|adjust|fit a|and|then|or|too please|perfect|fine|normal|normally|works well|"
    r"not broken|no (?:fault|issue|problem)\w*|available|price|what|where|when|how|why|which)\b"
)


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
    if not reason:
        tail = focus[match["predicate"] :]
        if CONTEST.search(tail):
            reason = "competing_predicate"
        x = local(tail, table)
        scores.update(
            {k: h.score(x, vector, lang) for k, h in head.heads.items() if k != "sentence"}
        )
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
        action="review" if reason else "ask",
        reason=reason or "confirmed_part",
    )


class Components:
    """Pin order-local evidence twice without holding either lock during model execution."""

    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None, book=None, model=None):
        self.base = Spans(origin, catalog=catalog)
        self.catalog = catalog
        self.book = book if book is not None else Book()
        require(type(self.book) is Book, "host component book required")
        doc = read(MODEL) if model is None else model
        self.heads = load(doc)
        self.selected = doc["selected"]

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
