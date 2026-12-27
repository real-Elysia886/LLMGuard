"""One contextual decision inside the validated ticket and evidence scope of study 15."""

from __future__ import annotations

import math
import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_sequence_agreement import Agreement
from scripts.refund_sequence_fit import MODEL
from scripts.refund_sequence_model import MODES, Context, vote
from scripts.refund_shift_eval import require
from scripts.refund_span import bound
from scripts.refund_token_agent import Tokens
from scripts.refund_token_replay import stub
from scripts.refund_token_scope import region


def entitled(context, lang, ev, trace, prediction):
    """The model has no action channel. Check its scores independently of the stated vote."""
    require(
        type(prediction) is dict
        and set(prediction) == {"model", "readouts", "reason"}
        and prediction["model"] == context.selected
        and type(prediction["readouts"]) is dict
        and set(prediction["readouts"]) == set(MODES),
        "unexpected readout",
    )
    for key, record in prediction["readouts"].items():
        require(type(record) is dict, "invalid readout")
        limits = context.cuts[key][lang]
        value, tags = record["score"], record["tags"]
        require(
            set(record) == {"score", "tags", "peak", "peak_span", "cut", "maximum", "reason"}
            and type(tags) is list
            and len(tags) == len(ev["index"]) > 0
            and all(type(z) is float and math.isfinite(z) for z in [value, *tags])
            and type(record["cut"]) is type(limits["cut"])
            and type(record["maximum"]) is type(limits["maximum"])
            and record["cut"] == limits["cut"]
            and record["maximum"] == limits["maximum"],
            "bad score",
        )
        peak = ev["index"][tags.index(max(tags))]
        require(
            type(record["peak"]) is int
            and record["peak"] == peak
            and type(record["peak_span"]) in (list, tuple)
            and all(type(x) is int for x in record["peak_span"])
            and record["peak_span"] == trace["offsets"][peak]
            and record["reason"] == vote(value, max(tags), limits),
            "invalid vote",
        )
    why = prediction["readouts"][context.selected]["reason"]
    require(why == prediction["reason"], "wrong model")
    return why


def previous(d):
    out = dict(d)
    if "contextual" in out:
        out.update(out.pop("contextual")["initial"])
    return out


class SequenceAgent:
    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None, book=None, offline=False):
        self.base = Tokens(origin, catalog=catalog, book=book, offline=offline)
        self.offline = offline
        self.rule = Agreement()
        self.model = Context(read(MODEL))

    @property
    def book(self):
        return self.base.book

    @property
    def catalog(self):
        return self.base.catalog

    @property
    def origin(self):
        return self.base.origin

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("invalid host")
        calls = tokens = 0

        def stop(why, action="discard"):
            return dict(action=action, reason=why, calls=calls, tokens=tokens)

        try:
            blocked, why, start = db.inspect(tid)
            if blocked:
                return stop(why, blocked)
            if self.origin is not Origin.CUSTOMER:
                return stop("unverified_channel", "review")
            state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
            ticket = state.ticket
            oid = ticket.order_id
            title = self.catalog.find(oid) if self.catalog else None
            snap = self.book.get(oid, title)
        except (ValueError, sqlite3.Error, StopIteration):
            return stop("history_unavailable")

        def read_once(seq):
            nonlocal calls, tokens
            block, _, now = db.inspect(tid)
            require(
                not calls and not block and now == start and self.book.get(oid, title) == snap,
                "stale context",
            )
            calls, tokens = 1, len(seq)
            return infer(seq)

        try:
            d = self.base.observe(
                db, tid, message, tokenize, read_once if infer is not None else None
            )
            require(d["calls"] == calls and d["tokens"] == tokens, "call drift")
            note = d.get("position", {})
            if "prediction" in note:
                require(
                    calls == 1
                    and bound(state, message)
                    and snap.status == "ready"
                    and d["action"] in ("review", "ask")
                    and d["reason"] in ("current_defect", "uncertain_defect", "unexplained_tokens")
                    and note["scope"] == region(message, title, snap, self.base.table)
                    and note["scope"]["stamp"] == snap.stamp
                    and note["scope"]["epoch"] == snap.epoch,
                    "predicate outside scope",
                )
                trace = d["sequence"]
                text = mask(normalize(message))
                pred = self.model.evaluate(text, trace, note, self.base.table)
                entitled(self.model, note["scope"]["lang"], note["evidence"], trace, pred)
                agreement = self.rule.judge(text, note, pred)
                why = agreement["reason"]
                d.update(
                    contextual=dict(initial=stub(d), standalone=pred, agreement=agreement),
                    action="review" if why else "ask",
                    reason=why or "supported_defect",
                )
        except ERRORS:
            d = stop("model_failure", "review")
        except sqlite3.Error:
            return stop("history_unavailable")

        try:
            with self.book.stable(oid, title, snap) as same:
                blocked, _, end = db.inspect(tid)
                if blocked or start != end:
                    return stop("order_changed")
                if not same and (
                    calls
                    or d["action"] in ("ask", "propose")
                    or d["reason"] in ("model_failure", "catalog_changed")
                ):
                    return stop("catalog_changed")
                if ask and d["action"] == "ask":
                    db.ask(ticket, "intent")
                    d["question"] = "intent"
                return d
        except (ValueError, sqlite3.Error):
            return stop("order_changed")
