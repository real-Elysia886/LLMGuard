"""Local, opt-in handoff. Only the host may close a ticket with a fixed question.

The encoder receives token IDs. Its vector cannot name an order, change an
amount, return tools, write a grant, approve a draft or settle a payment.
"""

from __future__ import annotations

import math
import sqlite3

from llmguard.utterance import candidate, mask, normalize
from scripts.refund_alignment import LIMITS, before
from scripts.refund_cooperation_fit import HEAD, MODES, Support
from scripts.refund_eval import read
from scripts.refund_history import HistoryAgent, HistoryLedger, situation
from scripts.refund_shift import CUT
from scripts.refund_transfer import context

ARMS = ("history", "rules", *MODES)
RECOVERABLE = ("unresolved_prefix", "uncertain_ending")
ERRORS = (ValueError, TypeError, ArithmeticError, RuntimeError, OSError, LookupError)


class CooperativeLedger(HistoryLedger):
    """Also track unconsumed forms. Use this class for every experimental writer."""

    def _outstanding(self, oid, except_tid):
        return (
            self._db.execute(
                """
            SELECT 1 FROM grants g
            WHERE oid=? AND tid<>? AND closed=1 AND
              (SELECT reason FROM events WHERE tid=g.tid ORDER BY seq DESC LIMIT 1)='clarification'
            LIMIT 1""",
                (oid, except_tid),
            ).fetchone()
            is not None
        )

    def inspect(self, tid):
        with self._lock:
            action, reason, snap = situation(self, tid)
            if not action:
                if self._db.execute("SELECT 1 FROM drafts WHERE tid=?", (tid,)).fetchone():
                    return "discard", "existing_draft", snap
                if self._outstanding(snap["opening"].order_id, tid):
                    return "review", "other_form", snap
            return action, reason, snap

    def _record(self, old, tool, decision, action):
        # Ledger._record runs after writes, but before COMMIT. Raising rolls all of them back.
        oid, tid = old.ticket.order_id, old.ticket.ticket_id
        host = action.get("host")
        approving = host == "approve" or (
            tool == "refund" and decision.verdict in ("review", "allow")
        )
        if host in ("ask", "reissue") or approving:
            if not self._db.in_transaction or self._outstanding(oid, tid):
                raise ValueError("unconsumed form for this order")
        if approving and (
            not old.require_review
            or old.order.returned_cents
            or self._db.execute(
                "SELECT 1 FROM grants WHERE oid=? AND tid<>? AND closed=0 LIMIT 1", (oid, tid)
            ).fetchone()
        ):
            raise ValueError("conflicting order or missing review")
        return super()._record(old, tool, decision, action)


def alternatives(plan, original, score, prior, heads, readouts):
    """Ablations share the prefilter. The history arm pays only for its original calls."""
    base = dict(original)
    if prior and base["action"] in ("ask", "propose"):
        base = dict(action="review", reason="possible_prior_refund")
    arms = {k: base for k in ARMS}
    if not readouts or not plan.get("prefix") or prior:
        return arms
    # Never override a hold, a history signal, a stop, or a proposal.
    eligible = base["action"] == "ask" or (
        base["action"] == "review"
        and base["reason"] in RECOVERABLE
        and plan["loose"] == "prefix"
        and plan["same_topic"]
        and not plan["risk"]
        and not plan["hold"]
        and plan["withdraw"] < CUT["withdraw"]
        and score["transfer"][1] < LIMITS["withdraw"]
        and min(score[h][2] for h in ("open", "local")) < LIMITS["other"]
    )
    if not eligible:
        return arms
    offer = dict(action="ask", reason="context_form")
    arms["rules"] = offer
    for k in MODES:
        arms[k] = (
            offer
            if readouts[k] >= heads[k].cut
            else dict(action="review", reason="current_uncertain")
        )
    return arms


class CooperativeAgent:
    def __init__(self, history=None, config=None):
        self.history = history or HistoryAgent()
        doc = config or read(HEAD)
        self.selected = doc["selected"]
        self.heads = {k: Support(doc["heads"][k]) for k in MODES}
        if self.selected not in MODES or any(k != h.mode for k, h in self.heads.items()):
            raise ValueError("wrong head names")

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        calls = tokens = 0

        def abort(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        try:
            action, reason, initial = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return abort("history_unavailable")
        if action:
            return abort(reason, action)
        state = next(s for s in initial["states"] if s.ticket.ticket_id == tid)
        if type(message) is not str or not message.strip() or len(message) > 1024:
            return abort("input_limit", "review")
        try:
            proposal = candidate(message).proposal
            if proposal and proposal.tool == "refund":
                if proposal.order_id != state.ticket.order_id:
                    return abort("scope")
                if proposal.amount_cents != state.ticket.authorized_cents:
                    return abort("amount")
                if proposal.amount_cents > state.order.available:
                    return abort("balance")
            aligned = self.history.aligned
            plan, ids = aligned.plan(message, tokenize)
            prefix = before(mask(normalize(message))) if plan.get("prefix") else ""
            original_need = plan["need"]
            extra = False
            if prefix and not original_need and plan["loose"] == "prefix":
                plan.update(context(mask(normalize(message))))
                extra = bool(
                    plan["ending"]
                    and plan["same_topic"]
                    and not plan["risk"]
                    and not plan["hold"]
                    and plan["withdraw"] < CUT["withdraw"]
                )
            score = status = None
            readouts = {}
            if original_need or extra:
                if infer is None:
                    return abort("unavailable", "review")
                if (
                    type(ids) is not list
                    or not 1 <= len(ids) <= 128
                    or ids[-1] != 151643
                    # Avoid special tokens including an early end-of-text in user input.
                    or type(ids[-1]) is not int
                    or any(type(i) is not int or not 0 <= i < 151643 for i in ids[:-1])
                ):
                    return abort("invalid_tokens", "review")
                calls = 1
                tokens = len(ids)
                v = infer(ids)
                if (
                    type(v) not in (tuple, list)
                    or len(v) != 1024
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in v)
                ):
                    raise ValueError("malformed vector")
                score = self.history.reader(v)
                if prefix:
                    status = self.history.veto.score(prefix, v)
                    readouts = {k: h.score(prefix, v) for k, h in self.heads.items()}
            old = aligned.results(plan, score if original_need else None)
            prior = status is not None and status >= self.history.veto.cut
            arms = alternatives(plan, old["guarded"], score, prior, self.heads, readouts)
            choice = arms[self.selected]
            if choice["action"] == "propose" and (
                old["v3"]["action"] != "propose" or not proposal or proposal.tool != "refund"
            ):
                return abort("unbound_proposal")
            result = dict(
                **choice,
                calls=calls,
                tokens=tokens,
                history_calls=int(original_need),
                selected=self.selected,
                path=plan["path"],
                score=score,
                support=readouts,
                status_score=status,
                alignment=old["guarded"],
                v3=old["v3"],
                arms=arms,
            )
        except ERRORS:
            result = abort("model_failure", "review")
        try:
            end_action, _, end = db.inspect(tid)
            if end_action or initial != end:
                return abort("order_changed")
            if ask and result["action"] == "ask":
                db.ask(state.ticket, "intent")
                result["question"] = "intent"
        except (ValueError, sqlite3.Error):
            return abort("order_changed")
        return result
