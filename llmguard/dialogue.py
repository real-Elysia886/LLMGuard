"""Host-side decision to ask for a fresh instruction, outside the model budget."""

from __future__ import annotations

import re
from typing import Any

from llmguard.clause import scoped_request
from llmguard.ledger import QUESTIONS, Ledger
from llmguard.utterance import candidate

_PART = re.compile(r"(?:同一|这个|那个|该|机械|电子|汽车|更换的|损坏的)零件")


def live_text(text: str, planner: str) -> str:
    """Disambiguate the noun 'part' only in a separate background clause.

    Keep the experimental parser unchanged. The corrected reading must agree
    with the original scoped amount and still go through the sentence gate.
    """
    if planner not in ("hybrid", "student", "linear") or not _PART.search(text):
        return text
    original = scoped_request(text)
    if original.reason != "context_candidate" or candidate(text).reason != "unsupported":
        return text
    changed = _PART.sub(lambda m: m[0][:-2] + "部件", text)
    checked = candidate(changed)
    if checked.reason == "check_intent" and checked.proposal == original.proposal:
        return changed
    return text


def question_code(
    draft: dict[str, Any] | None, message: str = "", score: float | None = None
) -> str | None:
    if not draft or draft["proposal"]["tool"] != "defer":
        return None
    from llmguard.agent import _STOP as denied
    from llmguard.utterance import _STOP as deferred

    if denied.search(message) or deferred.search(message):
        return None
    reason = draft["reason"]
    # Negative margins favor no action. Do not solicit a payment in this case.
    if reason == "abstain" and score is not None and score < 0:
        return None
    if reason == "ambiguous" and re.search(
        r"[?？]|进度|查|状态|到账|\b(?:status|balance|check)\b", message, re.I
    ):
        return "request"
    if reason == "ambiguous":
        return "amount"
    if reason in ("unresolved_context", "context_scope", "abstain", "context_limit"):
        return "intent"
    if reason == "unsupported":
        return "details"
    # Do not invite users to override a cancellation or an inference outage.
    return None


def request_details(
    db: Ledger, result: dict[str, Any], message: str = "", score: float | None = None
) -> None:
    """Pin the clarification to the message, even if another client cancels it."""
    execution = result["execution"]
    code = question_code(result["draft"], message, score)
    if code is None or execution["status"] != "defer":
        return
    state = db.state(execution["ticket"])
    try:
        outcome = db.ask(state.ticket, code)
    except ValueError:
        current = db.state(state.ticket.ticket_id)
        if not (current.closed or current.committed):
            raise
        execution["status"] = "already_committed" if current.committed else "declined"
        return
    execution.update(
        status=outcome.decision.reason,
        revision=outcome.after.revision,
        remaining_cents=outcome.after.order.available,
    )
    result["clarification"] = QUESTIONS[code]
