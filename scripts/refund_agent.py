"""Read-only, state-aware routing. The host owns every ticket transition."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from llmguard.guard import State
from llmguard.ledger import Ledger
from llmguard.utterance import candidate
from scripts.refund_context import confirmed
from scripts.refund_context import route as context_route
from scripts.refund_data import rows
from scripts.refund_policy import followup
from scripts.refund_trial import LOCK as LOCK

SCHEMA = "llmguard.refund.agent-v3"
PHASES = (
    "new",
    "awaiting_review",
    "approved_pending_commit",
    "closed",
    "withdrawn",
    "committed",
    "in_progress",
)
V3_POLICY = "dev_zero_wrong_max_recall_min_calls"


@dataclass(frozen=True)
class AgentContext:
    phase: str = "new"
    follow_up: bool = False

    def __post_init__(self):
        if self.phase not in PHASES:
            raise ValueError("unknown agent phase")
        if type(self.follow_up) is not bool:
            raise ValueError("follow_up must be bool")

    @property
    def reason(self):
        if self.phase == "committed":
            return "already_committed"
        if self.phase in ("closed", "withdrawn"):
            return self.phase
        if self.follow_up:
            return "withdrawal_precedes_inference"
        if self.phase != "new":
            return "host_pending"
        return None


def _finite(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("expected finite margin")
    return x


def select_v3_screen(model):
    """Sweep tied margins together. Use only dev labels and the frozen Q8 cut."""
    dev = [r for r in rows("dev") if r.route()[0] != "host"]
    cal = model["calibration"]
    if not dev or set(cal) != {r.key for r in dev}:
        raise ValueError("development coverage changed")
    teacher = _finite(model["screen"]["teacher"])
    budget = len(dev) // 3
    ordered = sorted(dev, key=lambda r: _finite(cal[r.key]["distilled"]), reverse=True)
    correct = wrong = calls = positive = 0
    candidates = []
    for i, r in enumerate(ordered, 1):
        current = cal[r.key]["distilled"]
        positive += r.gold
        keep = _finite(cal[r.key]["lora"]) >= teacher
        if not followup(r.text) or confirmed(r.text):
            calls += 1
            correct += r.gold and keep
            wrong += not r.gold and keep
        lower = cal[ordered[i].key]["distilled"] if i < len(dev) else current - 1
        if lower == current or wrong or calls > budget:
            continue
        cut = round((current + lower) / 2, 6)
        if not lower < cut <= current:
            cut = current
        candidates.append((correct, -calls, cut, i, positive))
    if not candidates:
        raise ValueError("no feasible development threshold")
    correct, cost, cut, selected, positive = max(candidates)
    return dict(
        student=cut,
        teacher=teacher,
        selected=selected,
        positive=positive,
        fallback=False,
        policy=V3_POLICY,
        development_correct=correct,
        development_wrong=0,
        development_calls=-cost,
        development_call_budget=budget,
    )


def v3_model(model):
    return dict(copy.deepcopy(model), screen=select_v3_screen(model))


def _decision(context, result):
    path = result["path"]
    keep = result["keep"]
    reasons = {
        "q8": "teacher_accept" if keep else "teacher_veto",
        "manual": "uncertain_ending",
        "student": "screen_veto",
        "too_long": "token_limit",
        "ambiguous": "mask_failed",
        "needs_review": "encoder_off",
    }
    reason = reasons.get(path, result.get("reason"))
    action = (
        "propose"
        if keep
        else "review"
        if path in ("manual", "needs_review", "too_long", "ambiguous")
        else "stop"
    )
    return dict(
        result,
        schema=SCHEMA,
        phase=context.phase,
        follow_up=context.follow_up,
        reason=reason,
        advice=action,
        requires_review=action != "stop",
    )


def _stop(context, reason):
    return _decision(context, dict(path="state", reason=reason, keep=False, calls=0, tokens=0))


def validate_decision(value, screen=None):
    """Check types and cross-field invariants. Replaying the message checks grounding."""
    if value.get("schema") != SCHEMA or value.get("phase") not in PHASES:
        raise ValueError("invalid agent decision schema")
    ctx = AgentContext(value["phase"], value.get("follow_up"))
    path = value.get("path")
    if (
        type(value.get("keep")) is not bool
        or type(value.get("calls")) is not int
        or type(value.get("tokens")) is not int
    ):
        raise ValueError("invalid decision field")
    if path != "q8" and (value["calls"] or value["tokens"]):
        raise ValueError("non-Q8 path used inference")
    if path not in (
        "state",
        "host",
        "q8",
        "student",
        "manual",
        "too_long",
        "ambiguous",
        "needs_review",
    ):
        raise ValueError("unknown route")
    if ctx.reason is not None and path != "state":
        raise ValueError("bypassed state gate")
    fields = {
        "schema",
        "phase",
        "follow_up",
        "path",
        "reason",
        "keep",
        "calls",
        "tokens",
        "advice",
        "requires_review",
    }
    if "ms" in value:
        fields.add("ms")
        if _finite(value["ms"]) <= 0:
            raise ValueError("invalid time")
    if path == "state" and (
        value.get("reason") != ctx.reason
        if ctx.reason
        else value.get("reason") not in ("scope", "amount", "balance", "stale")
    ):
        raise ValueError("invalid state reason")
    if path in ("student", "manual", "q8", "needs_review"):
        fields.add("student")
        student = _finite(value.get("student"))
        if screen and (student < screen["student"]) != (path == "student"):
            raise ValueError("student decision mismatch")
    if path == "q8":
        fields.add("teacher")
        teacher = _finite(value.get("teacher"))
        if (
            value["calls"] != 1
            or not 1 <= value["tokens"] <= 128
            or (screen and value["keep"] != (teacher >= screen["teacher"]))
        ):
            raise ValueError("invalid Q8 decision")
    elif path != "host" and value["keep"]:
        raise ValueError("only a grounded candidate can be kept")
    if (
        set(value) != fields
        or type(value["requires_review"]) is not bool
        or not isinstance(value["reason"], str)
        or value != _decision(ctx, value)
    ):
        raise ValueError("incorrect decision fields")


class Router:
    """Calibrate once per experiment. Neither model receives a grant or ledger handle."""

    def __init__(self, lock, *, baseline=False):
        if lock.get("schema") != "llmguard.context.v1":
            raise ValueError("unexpected context lock")
        self.model = copy.deepcopy(lock["model"]) if baseline else v3_model(lock["model"])

    def route(self, message, context, tokenize, infer):
        if not isinstance(context, AgentContext):
            raise ValueError("expected AgentContext")
        if context.reason:
            return _stop(context, context.reason)
        result = context_route(message, "combined", None, self.model, tokenize, infer)
        value = _decision(context, result)
        validate_decision(value, self.model["screen"])
        return value

    def observe(self, db: Ledger, tid, message, tokenize, infer, *, follow_up=False):
        """Inspect one host-received message, then recheck the snapshot after inference.

        No state changes here. The caller must serialize receipt of any later message.
        A stale result retains its cost and original score but loses proposal eligibility.
        """
        before, context, version = snapshot(db, tid, follow_up)
        reason = context.reason
        if not reason:
            proposal = candidate(message).proposal
            if proposal and proposal.tool == "refund":
                if proposal.order_id != before.ticket.order_id:
                    reason = "scope"
                elif proposal.amount_cents != before.ticket.authorized_cents:
                    reason = "amount"
                elif proposal.amount_cents > before.order.available:
                    reason = "balance"
        result = _stop(context, reason) if reason else self.route(message, context, tokenize, infer)
        validate_decision(result, self.model["screen"])
        after, end, current = snapshot(db, tid, False)
        stale = before != after or current != version
        return dict(
            decision=result,
            end_phase=end.phase,
            stale=stale,
            advice="discard" if stale else result["advice"],
            eligible=result["keep"] and not stale,
        )


def snapshot(db: Ledger, tid, follow_up):
    """Use one consistent order snapshot. Pending revision zero is meaningful."""
    oid = db.state(tid).ticket.order_id
    data = db.snapshot(oid)
    state: State = next(s for s in data["states"] if s.ticket.ticket_id == tid)
    events = [e for e in data["events"] if e[1] == tid]
    if state.committed:
        phase = "committed"
    elif state.closed:
        phase = "withdrawn" if any(e[4] in ("suspended", "revoked") for e in events) else "closed"
    elif state.approved is not None:
        phase = "approved_pending_commit"
    elif state.pending is not None:
        phase = "awaiting_review"
    elif len(events) == 1 and events[0][4] == "received" and state.require_review:
        phase = "new"
    else:
        phase = "in_progress"
    return state, AgentContext(phase, follow_up), events[-1][0] if events else 0
