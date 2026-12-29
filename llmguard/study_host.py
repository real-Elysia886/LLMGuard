"""Opt-in study intake. Keep the original readers and their recorded inputs immutable."""

from __future__ import annotations

import re
from typing import Any

from llmguard.agent import Draft, execute, validate_request
from llmguard.guard import Proposal
from llmguard.live import Clarifier
from llmguard.probe import Readout
from llmguard.providers import LLMProvider
from llmguard.research_host import (
    Prepared,
    ResearchWorkbench,
)
from llmguard.research_host import handle_request as previous_intake
from llmguard.research_host import prepare as previous_prepare
from llmguard.scope import Mention, Scope
from llmguard.session import Ledger

# Match the entire message. A single literal anywhere in an unresolved
# utterance is insufficient (it could be a cost, a limit or an old price).
_CURRENT = re.compile(
    r"\s*(?:请把|请将)?\s*编号\s*(?:为|是)?\s*"
    r"(?P<oid>(?=[a-zA-Z0-9_-]*[0-9])[a-zA-Z0-9][a-zA-Z0-9_-]{0,39})"
    r"\s*(?:这单|这笔订单|本单|该单|的?订单)\s*[,，]?\s*(?:请|帮我)?退(?:款|我|回)?"
    r"\s*(?P<amount>(?P<yuan>[1-9][0-9]{0,5})\s*元)\s*[。！!]?\s*"
)


def _literal(text: str) -> Prepared | None:
    m = _CURRENT.fullmatch(text)
    if not m:
        return None
    amount = 100 * int(m["yuan"])
    scope = Scope(
        m["oid"],
        (Mention(*m.span("oid"), "order"),),
        (m.span("amount"),),
        False,
        True,
        None,
        amount,
    )
    return Prepared(
        text,
        scope,
        rule="current_number",
        action=Proposal("refund", m["oid"], amount),
        spans=((*m.span("oid"), "order"), (*m.span("yuan"), "yuan")),
    )


def prepare(text: str) -> Prepared:
    validate_request(text)
    return _literal(text) or previous_prepare(text)


def plan_request(
    request: str, provider: LLMProvider | None = None, *, readout: Readout | None = None
) -> Draft:
    if provider is not None or readout is not None:
        return previous_prepare(request).draft(provider, readout)
    return prepare(request).draft(None, None)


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
    validate_request(request)
    prepared = _literal(request)
    if not prepared or provider is not None or readout is not None or follow_up is not False:
        return previous_intake(
            db,
            tid,
            request,
            provider,
            follow_up=follow_up,
            readout=readout,
            message_id=message_id,
            clarifier=clarifier,
        )
    status = db.deliver(tid, request, False, message_id)
    output: dict[str, Any] = {"draft": None}
    execution: dict[str, Any] = {"events": []}
    if status == "received":
        ticket, action = db.state(tid).ticket, prepared.action
        output["scope_evidence"] = prepared.evidence()
        if (
            action is not None
            and action.order_id == ticket.order_id
            and action.amount_cents == ticket.authorized_cents
        ):
            output["draft"] = prepared.draft(None, None).document()
            execution = execute(db, tid, action)
            status = execution["status"]
        else:
            output.update(held="host_scope", draft=Draft(None, "host_scope").document())
            status = "defer"
    execution.update(db.recovery(tid), status=status, accepted=status != "redelivery")
    output["execution"] = execution
    return output


class StudyWorkbench(ResearchWorkbench):
    intake = staticmethod(handle_request)
