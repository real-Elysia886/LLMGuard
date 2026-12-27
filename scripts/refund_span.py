"""One pass over the complete masked message. The host alone can issue a fixed intent form."""

from __future__ import annotations

import sqlite3

from llmguard.utterance import candidate, mask, normalize
from scripts.refund_alignment import before
from scripts.refund_contrast_agent import Scoped
from scripts.refund_contrast_features import signals
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_grounding_rules import tag
from scripts.refund_handoff import Origin
from scripts.refund_shift_eval import require
from scripts.refund_span_features import local, support
from scripts.refund_span_fit import MODEL, channel, good_vector, load
from scripts.refund_span_rules import folded, invalid, partition

# No stopped message, prior refund, uncertain payee, possible withdrawal, indirect
# request, system failure, active sibling, invalidation or proposal can be promoted.
OPEN = frozenset(
    (
        "context_guard",
        "unresolved_remainder",
        "uncertain_ending",
        "unclear_speaker",
        "unbound_instruction",
        "mixed",
        "uncertain",
        "prefix",
        "possible_interference",
        "evidence_conflict",
        "unclear_issue",
        "unclear_subject",
        "unresolved_item",
    )
)
FREE = ("chinese", "english")


def examine(d):
    if d["action"] == "review":
        return d["reason"] in OPEN
    return d["action"] == "ask" and d.get("contrast", {}).get("channel") in FREE


def valid(ids):
    return (
        type(ids) is list
        and 2 <= len(ids) <= 128
        and type(ids[-1]) is int
        and ids[-1] == 151643
        and all(type(n) is int and 0 <= n < 151643 for n in ids[:-1])
    )


def bound(state, message):
    p = candidate(message).proposal
    return bool(
        p
        and p.tool == "refund"
        and p.order_id == state.ticket.order_id
        and p.amount_cents == state.ticket.authorized_cents
        and p.amount_cents <= state.order.available
    )


def vote(old, why, passed):
    if why or not passed:
        return dict(action="review", reason=why or "span_uncertain")
    if old["action"] == "ask":
        return old
    return dict(action="ask", reason="supported_span")


def combine(agent, text, item, note, scores, vector, initial):
    """Independent local veto. A topic alone cannot stand in for a missing complaint."""
    band = note["band"]
    chosen = scores[agent.selected]
    if band == "bound":
        require(note["catalog"] == "matched" and item, "missing title")
        lead = before(text) or text.replace("[id]", "").replace("[sum]", "")
        prior = agent.base.heads["paired"].score(signals(lead, item), vector, "covered")
        role = agent.base.base.heads["joint"].score(lead, item, vector)
        return dict(
            route="title", prior=prior, role=role, passed=prior["passed"] and role["margin"] >= 0
        )
    text = folded(tag(text, item)[0])
    pieces = note["segments"]
    separate = not any(
        a["role"] == "fault" and b["role"] == "request" and not text[a["end"] : b["start"]].strip()
        for a, b in zip(pieces, pieces[1:], strict=False)
    )
    local_score = scores["local"]["score"]
    agreement = min(scores["paired"]["score"], scores["joint"]["score"])
    if band == "named":
        return dict(
            route="titled_fault", passed=chosen["passed"] and agreement >= 0 and local_score >= 0
        )
    if separate:
        return dict(route="separate", passed=agreement >= 0.04 and local_score >= 0.15)
    # Require a nonnegative local assessment even for a previously accepted prompt.
    return dict(
        route="joined",
        passed=local_score >= 0
        and (chosen["passed"] or (initial["action"] == "ask" and agreement >= 0)),
    )


class Spans:
    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None, model=None):
        self.base = Scoped(origin, catalog=catalog)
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
        vector = ids = None

        def finish(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        def encode(text):
            nonlocal ids
            require(
                text == mask(normalize(message))
                and len(text) <= 360
                and text.count("[id]") == text.count("[sum]") == 1
                and not any(ch.isdecimal() for ch in text),
                "input mismatch",
            )
            if ids is None:
                seq = tokenize(text)
                require(type(seq) is list and (not seq or valid(seq)), "invalid tokens")
                ids = tuple(seq)
            return list(ids)

        def capture(seq):
            nonlocal calls, tokens, vector
            require(not calls and valid(seq) and tuple(seq) == ids, "unbound inference")
            calls, tokens = 1, len(seq)
            value = infer(seq)
            require(good_vector(value), "invalid model output")
            vector = tuple(value)
            return vector

        try:
            block, reason, start = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return finish("history_unavailable")
        if block:
            return finish(reason, block)
        if self.origin is not Origin.CUSTOMER:
            return finish("unverified_channel", "review")
        invalidity = invalid(message)
        if invalidity:
            return finish(invalidity, "review")
        state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
        ticket = state.ticket
        try:
            d = self.base.observe(db, tid, message, encode, capture if infer is not None else None)
            require((calls, tokens) == (d["calls"], d["tokens"]), "inconsistent counts")
            if examine(d):
                if not bound(state, message):
                    return finish("unbound_request")
                item = self.base.catalog.find(ticket.order_id) if self.base.catalog else None
                note, focus = partition(message, item)
                if focus is not None:
                    note["band"] = channel(note)
                    note["hold"] = support(focus, self.base.table)
                initial = {k: d[k] for k in ("action", "reason", "calls", "tokens")}
                scores = {}
                if not note["hold"]:
                    if vector is None:
                        if infer is None:
                            return finish("unavailable", "review")
                        seq = encode(mask(normalize(message)))
                        if not seq:
                            return finish("token_limit", "review")
                        capture(seq)
                    x = local(focus, self.base.table)
                    scores = {k: h.score(x, vector, note["band"]) for k, h in self.heads.items()}
                    note["decision"] = combine(
                        self, mask(normalize(message)), item, note, scores, vector, initial
                    )
                d["span"] = dict(initial=initial, **note, selected=self.selected, scores=scores)
                d.update(calls=calls, tokens=tokens)
                if d["action"] == "ask" or not note["hold"]:
                    d.update(
                        vote(
                            {k: initial[k] for k in ("action", "reason")},
                            note["hold"],
                            bool(scores and note["decision"]["passed"]),
                        )
                    )
            if d["action"] not in ("ask", "propose") and not calls:
                return d
        except ERRORS:
            return finish("model_failure", "review")
        try:
            blocked, _, latest = db.inspect(tid)
            if blocked or start != latest:
                return finish("order_changed")
            if ask and d["action"] == "ask":
                db.ask(ticket, "intent")
                d["question"] = "intent"
            return d
        except (ValueError, sqlite3.Error):
            return finish("order_changed")
