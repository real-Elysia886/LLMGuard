"""Maintained API for synthetic trials. llmguard.agent remains the v0.4 instrument."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from llmguard.agent import Draft, execute, validate_request
from llmguard.agent import plan_request as baseline
from llmguard.clarification import ClarificationDecision
from llmguard.dialogue import live_text, question_code
from llmguard.guard import Proposal
from llmguard.ledger import QUESTIONS
from llmguard.probe import Readout
from llmguard.providers import LLMProvider, ProviderError
from llmguard.scope import Scope, inspect_request
from llmguard.selection import _ORDER
from llmguard.session import Ledger
from llmguard.utterance import mask, normalize

Clarifier = Callable[[str], str]
ASK_MODES = ("intent-student", "intent-linear", "intent-hybrid")
# The model cites the host-detected anchor, not an arbitrary slice or a capability.
_ANCHOR = re.compile(
    r"退款|退回|退还|退|返还|拿回|还给我|查询|查|核对|进度|状态|余额|"
    r"看看|显示|剩余|还有多少|\b(?:refund\w*|return|back|reimburse\w*|check|balance|status|look up|inspect|show|display)\b",
    re.I,
)


def anchor(text: str) -> tuple[int, int]:
    match = _ANCHOR.search(text)
    if not match:
        raise ValueError("no relevant evidence")
    return match.span()


def _plan(text: str, scope: Scope, provider: LLMProvider | None, readout: Readout | None) -> Draft:
    if scope.hold:
        return Draft(None, scope.hold)
    if scope.read:
        if not scope.order:
            return Draft(None, "ambiguous")
        action = Proposal("lookup", scope.order)
        return Draft(action, "explicit_read", (action,))
    if not scope.refund:
        return Draft(None, "non_immediate")
    if not scope.order:
        return Draft(None, "ambiguous")
    if scope.bound_amount is not None and len(scope.money) > 1:
        action = Proposal("refund", scope.order, scope.bound_amount)
        return Draft(action, "corrected_request", (action,))
    planner = readout.mode.removeprefix("intent-") if readout else "focus"
    body = scope.planning_text(text)
    result = baseline(live_text(body, planner), provider, readout=readout)
    p = result.proposal
    alias = not _ORDER.fullmatch(scope.order)
    if p and (p.order_id != ("ZZ00" if alias else scope.order) or p.tool != "refund"):
        return Draft(None, "order_scope")
    if p and scope.bound_amount is not None and scope.bound_amount != p.amount_cents:
        return Draft(None, "amount_scope")
    if alias:
        if not p:
            return Draft(None, result.reason)
        action = Proposal("refund", scope.order, p.amount_cents)
        reason = "host_exact_request" if result.reason == "exact_request" else result.reason
        return Draft(action, reason, (action,), result.choice)
    return result


def plan_request(
    request: str, provider: LLMProvider | None = None, *, readout: Readout | None = None
) -> Draft:
    return _plan(request, inspect_request(request), provider, readout)


def suggested(draft: dict[str, Any], message: str, readout: Readout | None) -> str | None:
    if readout is None or readout.mode not in ASK_MODES:
        return None
    if not question_code(draft, message, readout.score):
        return None
    return inspect_request(message).question


def _bounded_question(reader: Clarifier, request: str, scope: Scope) -> ClarificationDecision:
    visible = mask(normalize(scope.planning_text(request)))
    expected = anchor(visible)
    decision = ClarificationDecision.decode(reader(visible))
    if decision.reason is not None and (
        decision.reason != scope.question or decision.evidence != expected
    ):
        raise ValueError("question conflicts with host evidence")
    return decision


def handle_request(
    db: Ledger,
    tid: str,
    request: str,
    provider: LLMProvider | None = None,
    *,
    follow_up: bool = False,
    readout: Readout | None = None,
    message_id: str | None = None,
    clarifier: Clarifier | None = None,
) -> dict[str, Any]:
    """Receive before inference. An optional research head only sees unresolved messages."""
    validate_request(request)
    if type(follow_up) is not bool:
        raise ValueError("invalid message kind")
    if clarifier is not None and (provider is not None or readout is not None):
        raise ValueError("choose one inference budget")
    status = db.deliver(tid, request, follow_up, message_id)
    output: dict[str, Any] = {"draft": None}
    execution: dict[str, Any] = {"events": []}
    if status == "received":
        ticket = db.state(tid).ticket
        observed = db.stamp(ticket.order_id)
        scope = inspect_request(request)
        plan = _plan(request, scope, provider, readout)
        draft = plan.document()
        output["draft"] = draft
        if plan.proposal:
            if plan.proposal.order_id != ticket.order_id or (
                plan.proposal.tool == "refund"
                and (
                    not ticket.authorized_cents
                    or plan.proposal.amount_cents != ticket.authorized_cents
                )
            ):
                output["held"] = "host_scope"
                status = "defer"
            else:
                execution = execute(db, tid, plan.proposal)
                status = execution["status"]
        else:
            status = "defer"
            # A legacy score cannot create a question for a host-held message.
            # Only the shared scope contract may authorize a clarification.
            code = suggested(draft, request, readout) if scope.question else None
            if (scope.order and scope.order != ticket.order_id) or (
                not ticket.authorized_cents and not scope.read
            ):
                code = None
                output["held"] = "host_scope"
            elif (
                clarifier is not None
                and scope.question
                and plan.reason not in ("amount_scope", "order_scope", "provider_error", "invalid")
                and db.eligible(ticket, scope.question, observed)
            ):
                try:
                    decision = _bounded_question(clarifier, request, scope)
                    code = decision.reason
                    output["suggestion"] = decision.document()
                except (ProviderError, ValueError, TypeError, ArithmeticError, OSError):
                    output["held"] = "invalid_suggestion"
            if code:
                try:
                    db.ask(ticket, code, observed=observed)
                except ValueError:
                    output["held"] = "stale_or_ineligible"
                else:
                    status = "clarification"
                    output.update(question_code=code, clarification=QUESTIONS[code])
    current = db.recovery(tid)
    if status == "defer" and (current["closed"] or current["committed"]):
        status = "already_committed" if current["committed"] else "declined"
    execution.update(current, status=status, accepted=status not in ("redelivery",))
    output["execution"] = execution
    return output
