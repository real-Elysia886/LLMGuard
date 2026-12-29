"""Next-version clarification entrance with a deterministic source boundary."""

from __future__ import annotations

from typing import Any

from llmguard.agent import Draft, validate_request
from llmguard.live import Clarifier
from llmguard.live import handle_request as frozen_handle_request
from llmguard.live import plan_request as frozen_plan_request
from llmguard.probe import Readout
from llmguard.providers import LLMProvider
from llmguard.scope import Scope
from llmguard.session import Ledger
from llmguard.source_guard import inspect_request_next, source_evidence
from llmguard.workbench import Workbench


def _scope_evidence(scope: Scope, raw: str) -> dict[str, object]:
    """Serialize host-owned spans without allowing model output to alter them."""

    return {
        "order": scope.order,
        "mentions": [
            {"start": item.start, "end": item.end, "role": item.role} for item in scope.mentions
        ],
        "money": [
            {"start": start, "end": end, "text": raw[start:end]} for start, end in scope.money
        ],
        "read": scope.read,
        "refund": scope.refund,
        "hold": scope.hold,
        "bound_amount": scope.bound_amount,
        "start": scope.start,
    }


def plan_request(
    request: str, provider: LLMProvider | None = None, *, readout: Readout | None = None
) -> Draft:
    """Hold attributed text before delegating ordinary text to the frozen host."""

    validate_request(request)
    scope = inspect_request_next(request)
    if scope.hold:
        return Draft(None, scope.hold)
    return frozen_plan_request(request, provider, readout=readout)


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
    """Receive an attributed message, then stop without invoking inference."""

    validate_request(request)
    scope = inspect_request_next(request)
    if type(follow_up) is not bool:
        raise ValueError("invalid message kind")
    if clarifier is not None and (provider is not None or readout is not None):
        raise ValueError("choose one inference budget")
    evidence = source_evidence(request)
    if evidence is None and scope.hold != "deferred_or_past":
        result = frozen_handle_request(
            db,
            tid,
            request,
            provider,
            follow_up=follow_up,
            readout=readout,
            message_id=message_id,
            clarifier=clarifier,
        )
        if result["draft"] is not None:
            result["scope_evidence"] = _scope_evidence(scope, request)
        return result

    status = db.deliver(tid, request, follow_up, message_id)
    current = db.recovery(tid)
    draft = None
    if status == "received":
        draft = Draft(None, scope.hold or "non_immediate").document()
        status = (
            "already_committed"
            if current["committed"]
            else "declined"
            if current["closed"]
            else "defer"
        )
    execution: dict[str, Any] = dict(
        current, status=status, accepted=status != "redelivery", events=[]
    )
    output: dict[str, Any] = {
        "draft": draft,
        "execution": execution,
        "held": "source_scope" if evidence else scope.hold,
        "scope_evidence": _scope_evidence(scope, request),
    }
    if evidence:
        output["source_evidence"] = evidence.document()
    return output


class WorkbenchNext(Workbench):
    """The existing workbench with the next-version intake boundary."""

    intake = staticmethod(handle_request)
    source_check = True
