"""Selective handoff for one received ticket. Model scores can only narrow v3 proposal authority."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from llmguard.ledger import Ledger
from llmguard.utterance import candidate, mask, normalize
from scripts.refund_agent import AgentContext, Router, snapshot
from scripts.refund_context import _ACK, confirmed
from scripts.refund_eval import read
from scripts.refund_inquiries import student
from scripts.refund_policy import _REFUND, followup
from scripts.refund_q8 import predict
from scripts.refund_shift_fit import MODEL, Semantic
from scripts.refund_trial import LOCK

ARMS = ("v3", "lexical", "local", "open", "guarded")
CUT = dict(rescue=0.60, lexical=0.50, propose=0.80, clarify=0.62, withdraw=0.10, mixed=0.05)
SPLIT = re.compile(r"[。，,；;.!?？！\n]+|\band\b", re.I)


def loose_clause(text):
    """An unrecognized clause next to a complete request must be read by a person."""

    def complete(part):
        return "[id]" in part and "[sum]" in part and _REFUND.search(part)

    for m in SPLIT.finditer(text):
        left, right = text[: m.start()], text[m.end() :]
        for part, extra, reason in ((left, right, "suffix"), (right, left, "prefix")):
            if complete(part):
                other = [x.strip() for x in SPLIT.split(extra) if x.strip()]
                if other and not all(_ACK.fullmatch(x) or x.casefold() == "please" for x in other):
                    return reason
    return None


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def verify_score(score):
    if (
        type(score) is not dict
        or set(score) != {"binary", "local", "open"}
        or not finite(score["binary"])
    ):
        raise ValueError("invalid semantic response")
    for name, n in (("local", 3), ("open", 4)):
        p = score[name]
        if (
            type(p) is not list
            or len(p) != n
            or not all(finite(v) and 0 <= v <= 1 for v in p)
            or abs(math.fsum(p) - 1) > 1e-6
        ):
            raise ValueError("invalid semantic distribution")


class Shared:
    def __init__(self, enc, binary, models=None):
        self.enc = enc
        self.binary = binary
        objects = read(MODEL)["models"] if models is None else models
        self.local = Semantic(objects["local"])
        self.open = Semantic(objects["open"])

    def __call__(self, ids):
        v = self.enc.embed(ids)
        return dict(
            binary=predict(v, self.binary), local=self.local.classify(v), open=self.open.classify(v)
        )


@dataclass(frozen=True)
class Result:
    action: str
    reason: str


def choose(plan, score, arm, teacher):
    if arm not in ARMS:
        raise ValueError("unknown comparison")
    path = plan["path"]
    if path == "host":
        if plan["keep"]:
            if arm == "v3" or plan["exact"]:
                return Result("propose", "host")
            return Result("review", "rule_only")
        return Result("stop", plan["reason"])
    if path in ("too_long", "ambiguous") or (path == "manual" and arm == "v3"):
        return Result("review", plan["reason"])
    if path not in ("needs_review", "student", "manual"):
        raise ValueError("unknown path")
    base = path == "needs_review"
    if arm == "v3":
        if not base:
            return Result("stop", "screen_veto")
        if score is None:
            return Result("review", "unavailable")
        if score["binary"] >= teacher:
            return Result("propose", "v3")
        return Result("stop", "teacher_veto")
    if not plan["need"]:
        return (
            Result("review", "uncertain_ending")
            if plan["ending"]
            else Result("stop", "screen_veto")
        )
    if score is None:
        return Result("review", "unavailable")
    support = plan["priority"]
    if plan["withdraw"] >= CUT["withdraw"]:
        return Result("review", "possible_withdrawal")
    if arm == "lexical":
        request = 1.0
    else:
        probs = score["open" if arm == "guarded" else arm]
        request = probs[0]
        if probs[1] >= CUT["withdraw"]:
            return Result("review", "semantic_withdrawal")
        if len(probs) > 3 and probs[3] >= CUT["mixed"]:
            return Result("review", "mixed")
    if arm == "guarded" and plan["loose"]:
        if plan["loose"] == "prefix" and support >= CUT["rescue"] and request >= 0.90:
            return Result("ask", "check_context")
        # Independently corroborated terminal assent can trigger a fresh form only.
        if (
            plan["follow"]
            and plan["confirm"] >= 0.50
            and support >= CUT["rescue"]
            and request >= CUT["propose"]
        ):
            return Result("ask", "check_confirmation")
        return Result("review", plan["loose"])
    # Never promote a veto, a manual route or a new model vote to approval.
    if (
        base
        and score["binary"] >= teacher
        and support >= CUT["lexical"]
        and request >= CUT["propose"]
    ):
        return Result("propose", "agreement")
    if support >= CUT["rescue"] and request >= CUT["clarify"]:
        return Result("ask", "fresh_instruction")
    return Result("review", "uncertain")


def restatement(oid, cents, lang):
    """Two exact controlled forms. The trusted host still checks ticket, amount and approval."""
    value = str(cents // 100) if cents % 100 == 0 else f"{cents // 100}.{cents % 100:02}"
    return (
        f"请给{oid}退款{value}元。"
        if lang == "zh"
        else f"Please refund {value} yuan for order {oid}."
    )


class ShiftAgent:
    """Read-only observation by default. Host-only clarification must be explicitly enabled."""

    def __init__(self):
        self.router = Router(read(LOCK))
        self.student = student()
        self.teacher = self.router.model["screen"]["teacher"]

    def plan(self, message, tokenize):
        ids = []

        def encode(text):
            nonlocal ids
            if (
                text != mask(normalize(message))
                or text.count("[id]") != 1
                or text.count("[sum]") != 1
                or len(text) > 360
                or re.search(r"\d", text)
            ):
                return []
            ids = tokenize(text)
            return ids

        base = self.router.route(message, AgentContext(), encode, None)
        path = base["path"]
        result = dict(path=path, reason=base["reason"], keep=base["keep"], need=False)
        if path == "host" and base["keep"]:
            p = candidate(message).proposal
            result["exact"] = p is not None and any(
                message == restatement(p.order_id, p.amount_cents, lang) for lang in ("zh", "en")
            )
        if path in ("student", "needs_review", "manual"):
            text = mask(normalize(message))
            intent = self.student.classify(text)
            ending = followup(text) and not confirmed(text)
            need = path == "needs_review" or intent["priority"] >= CUT["rescue"]
            result.update(
                need=need,
                ending=ending,
                follow=followup(text),
                confirm=intent["scores"][1],
                loose=loose_clause(text),
                priority=intent["priority"],
                withdraw=intent["scores"][2],
                margin=base["student"],
            )
        return result, ids

    def results(self, plan, score):
        if score is not None:
            verify_score(score)
        return {arm: vars(choose(plan, score, arm, self.teacher)) for arm in ARMS}

    def observe(self, db: Ledger, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool:
            raise ValueError("expected host clarification flag")
        state, ctx, version = snapshot(db, tid, False)

        def abort(reason):
            return dict(action="discard", reason=reason, calls=0, tokens=0)

        if ctx.reason:
            return abort(ctx.reason)
        draft = candidate(message)
        p = draft.proposal
        if p and p.tool == "refund":
            if p.order_id != state.ticket.order_id:
                return abort("scope")
            if p.amount_cents != state.ticket.authorized_cents:
                return abort("amount")
            if p.amount_cents > state.order.available:
                return abort("balance")
        calls = 0
        tokens = 0
        try:
            plan, ids = self.plan(message, tokenize)
            score = None
            if plan["need"] and infer is not None:
                calls = 1
                tokens = len(ids)
                score = infer(ids)
            variants = self.results(plan, score)
            result = dict(**variants["guarded"], plan=plan, score=score, arms=variants)
        except (ValueError, TypeError, ArithmeticError, RuntimeError, OSError):
            result = dict(action="review", reason="model_failure")
        result.update(calls=calls, tokens=tokens)
        end, _, current = snapshot(db, tid, False)
        if (state, version) != (end, current):
            return dict(result, action="discard", reason="stale")
        if ask and result["action"] == "ask":
            try:
                db.ask(state.ticket, "intent")
            except ValueError:
                return dict(result, action="discard", reason="stale")
            result["question"] = "intent"
        return result
