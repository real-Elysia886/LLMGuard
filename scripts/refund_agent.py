"""State-aware handoff for the read-only refund specialist.

The model may score a new message, but the host owns the ticket lifecycle.
This module keeps that contract explicit and makes the v3 student-to-Q8
handoff reproducible from the development split only.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.refund_context import confirmed
from scripts.refund_context import route as context_route
from scripts.refund_data import rows
from scripts.refund_policy import followup

LOCK = Path("evidence/refund-context-lock.json")
SCHEMA = "llmguard.refund.agent-v3"
PHASES = (
    "new",
    "awaiting_review",
    "approved_pending_commit",
    "closed",
    "withdrawn",
    "committed",
)
V3_POLICY = "dev_zero_wrong_max_recall_min_calls"
DEV_CALL_FRACTION = 1 / 3


@dataclass(frozen=True)
class AgentContext:
    """Host-owned lifecycle state supplied to the specialist."""

    phase: str = "new"
    follow_up: bool = False

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError("unknown agent phase")
        if type(self.follow_up) is not bool:
            raise ValueError("follow_up must be bool")


def _dev_rows() -> list[Any]:
    return [row for row in rows("dev") if row.route()[0] != "host"]


def select_v3_screen(model: dict[str, Any]) -> dict[str, Any]:
    """Choose the handoff threshold without looking at test or stress rows.

    Every candidate is evaluated against the locked development scores. The
    selection first maximizes correct positive decisions under a zero-wrong
    gate, then minimizes Q8 calls. This is a policy calibration, not a model
    refit.
    """

    calibration = model.get("calibration")
    base_screen = model.get("screen")
    if not isinstance(calibration, dict) or not isinstance(base_screen, dict):
        raise ValueError("missing locked calibration")
    dev = _dev_rows()
    if set(calibration) != {row.key for row in dev}:
        raise ValueError("development coverage changed")
    values = sorted({float(calibration[row.key]["distilled"]) for row in dev}, reverse=True)
    if not values:
        raise ValueError("empty development scores")
    teacher_cut = float(base_screen["teacher"])
    call_budget = max(1, int(len(dev) * DEV_CALL_FRACTION))
    candidates: list[tuple[int, int, float, int]] = []
    for index, value in enumerate(values):
        next_value = values[index + 1] if index + 1 < len(values) else value - 1.0
        threshold = (value + next_value) / 2.0
        correct = wrong = calls = selected = positive = 0
        for row in dev:
            score = float(calibration[row.key]["distilled"])
            keep = False
            if score >= threshold:
                selected += 1
                if row.gold:
                    positive += 1
                if followup(row.text) and not confirmed(row.text):
                    pass
                else:
                    calls += 1
                    keep = float(calibration[row.key]["lora"]) >= teacher_cut
            correct += int(row.gold and keep)
            wrong += int(not row.gold and keep)
        if wrong == 0 and calls <= call_budget:
            candidates.append((correct, -calls, threshold, selected))
    if not candidates:
        raise ValueError("development set has no zero-wrong threshold")
    correct, negative_calls, threshold, selected = max(candidates)
    positive = sum(
        row.gold and float(calibration[row.key]["distilled"]) >= threshold for row in dev
    )
    return {
        "student": round(threshold, 6),
        "teacher": teacher_cut,
        "selected": selected,
        "positive": int(positive),
        "fallback": False,
        "policy": V3_POLICY,
        "development_correct": correct,
        "development_wrong": 0,
        "development_calls": -negative_calls,
        "development_call_budget": call_budget,
    }


def v3_model(model: dict[str, Any]) -> dict[str, Any]:
    """Copy a locked model and replace only its calibrated handoff screen."""

    result = copy.deepcopy(model)
    result["screen"] = select_v3_screen(model)
    return result


def lock_digest(lock: dict[str, Any]) -> str:
    payload = json.dumps(lock, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def _state_result(context: AgentContext, reason: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "phase": context.phase,
        "follow_up": context.follow_up,
        "path": "state",
        "reason": reason,
        "keep": False,
        "calls": 0,
        "tokens": 0,
    }


def route_request(
    message: str,
    context: AgentContext,
    lock: dict[str, Any],
    tokenize: Callable[[str], list[int] | range],
    infer: Callable[[list[int] | range], float] | None,
) -> dict[str, Any]:
    """Route one message while preserving host-owned lifecycle boundaries."""

    if not isinstance(context, AgentContext):
        raise ValueError("expected AgentContext")
    if context.phase == "committed":
        return _state_result(context, "already_committed")
    if context.phase in ("closed", "withdrawn"):
        return _state_result(context, "closed")
    if context.phase != "new":
        return _state_result(context, "host_pending")
    if context.follow_up:
        return _state_result(context, "withdrawal_precedes_inference")
    if lock.get("schema") != "llmguard.context.v1":
        raise ValueError("unexpected context lock")
    result = context_route(
        message,
        "combined",
        lock,
        v3_model(lock["model"]),
        tokenize,
        infer,
    )
    return {
        "schema": SCHEMA,
        "phase": context.phase,
        "follow_up": context.follow_up,
        **result,
    }


def validate_decision(value: dict[str, Any]) -> None:
    """Reject malformed traces before they can be used as evidence."""

    if value.get("schema") != SCHEMA or value.get("phase") not in PHASES:
        raise ValueError("invalid agent decision schema")
    if type(value.get("follow_up")) is not bool:
        raise ValueError("invalid follow_up")
    if value.get("path") not in {
        "state",
        "host",
        "student",
        "manual",
        "q8",
        "too_long",
        "ambiguous",
        "needs_review",
    }:
        raise ValueError("invalid route path")
    for key in ("keep", "calls", "tokens"):
        if key not in value:
            raise ValueError("missing decision field")
    if (
        type(value["keep"]) is not bool
        or type(value["calls"]) is not int
        or type(value["tokens"]) is not int
    ):
        raise ValueError("invalid decision field")
    if value["calls"] not in (0, 1) or value["tokens"] < 0:
        raise ValueError("invalid inference budget")
    if (
        value["path"] in ("state", "host", "student", "manual", "too_long", "ambiguous")
        and value["calls"]
    ):
        raise ValueError("non-Q8 path called the model")
    if value["path"] == "state" and value["keep"]:
        raise ValueError("state gate cannot keep a refund")
