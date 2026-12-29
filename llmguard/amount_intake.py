"""Optional amount-question path for polite English requests.

A modal request may reach the same bounded reader. It can never itself
select an amount, produce a tool call or create a successor grant.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from llmguard.agent import Draft, validate_request
from llmguard.form_session import FormLedger
from llmguard.ledger import QUESTIONS
from llmguard.live import Clarifier, _bounded_question
from llmguard.providers import ProviderError
from llmguard.scope import Scope
from llmguard.study_host import handle_request, prepare

# Check an utterance as a whole. No trailing conditions or second clause.
_POLITE = re.compile(
    r"\s*(?:May|Could|Can) I (?P<verb>have) a refund "
    r"(?:for (?:[a-z]+ ){1,6}on |for |on )"
    r"(?:order )?(?P<order>[a-z]{1,5}[0-9]{2,8})\s*\?\s*",
    re.I | re.ASCII,
)
_OTHER = re.compile(
    r"\b(?:not|or|except|but|and|nor|without|before|after|only|someone|another|"
    r"other|her|his|their|old|previous|past|already|no|example|terms|policy|"
    r"rules|refunds|refund|payment|pending|late|instead|withdrawn)\b",
    re.I,
)


def polite_amount(text: str) -> Scope | None:
    validate_request(text)
    m = _POLITE.fullmatch(text)
    if not m:
        return None
    a, b = m.span("verb")
    if _OTHER.search(text[text.lower().index("refund", b) + len("refund") : m.start("order")]):
        return None
    original = prepare(text)
    # Only discard the false completed-tense interpretation. Recheck every
    # other constraint on an equal-width modal substitute. Never send the
    # substitute to the model, delivery log or evidence reader.
    checked = prepare(text[:a] + "seek" + text[b:])
    scope = checked.scope
    if (
        original.scope.hold != "non_immediate"
        or original.source
        or checked.source
        or scope.question != "amount"
        or scope.order != m["order"]
        or scope.mentions != original.scope.mentions
        or scope.read
        or scope.money
    ):
        return None
    return replace(original.scope, hold=None)


def receive(
    db: FormLedger,
    tid: str,
    request: str,
    *,
    clarifier: Clarifier,
    message_id: str | None = None,
) -> dict[str, Any]:
    scope = polite_amount(request)
    if scope is None:
        return handle_request(db, tid, request, clarifier=clarifier, message_id=message_id)
    status = db.deliver(tid, request, False, message_id)
    out: dict[str, Any] = {"draft": None}
    if status == "received":
        status = "defer"
        ticket = db.state(tid).ticket
        mark = db.stamp(ticket.order_id)
        out["draft"] = Draft(None, "modal_request").document()
        if ticket.order_id != scope.order or not db.eligible(ticket, "amount", mark):
            out["held"] = "host_scope"
        else:
            try:
                decision = _bounded_question(clarifier, request, scope)
            except (ValueError, TypeError, ArithmeticError, OSError, RuntimeError, ProviderError):
                out["held"] = "invalid_suggestion"
            else:
                out["suggestion"] = decision.document()
                if decision.reason == "amount":
                    try:
                        db.ask(ticket, "amount", observed=mark)
                    except ValueError:
                        out["held"] = "stale_or_ineligible"
                    else:
                        status = "clarification"
                        out.update(question_code="amount", clarification=QUESTIONS["amount"])
    state = db.recovery(tid)
    if status == "defer" and (state["closed"] or state["committed"]):
        status = "already_committed" if state["committed"] else "declined"
    out["execution"] = dict(state, status=status, events=[], accepted=status != "redelivery")
    return out
