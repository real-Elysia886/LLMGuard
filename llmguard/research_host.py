"""Experimental host for paired regressions. Preserve the studies' frozen intake code."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from llmguard.agent import Draft, execute, validate_request
from llmguard.form_session import _RETRACT, FormLedger
from llmguard.guard import Proposal, cents
from llmguard.ledger import QUESTIONS
from llmguard.live import Clarifier, _bounded_question, _plan, suggested
from llmguard.next_host import _scope_evidence
from llmguard.probe import Readout
from llmguard.providers import LLMProvider, ProviderError
from llmguard.scope import Scope, inspect_request
from llmguard.session import Ledger
from llmguard.source_guard import _NO_ACTION, _SOURCE_PATTERNS, SourceEvidence
from llmguard.workbench import Workbench

_ID = r"(?P<oid>(?=[a-zA-Z0-9_-]*[0-9])[a-zA-Z0-9][a-zA-Z0-9_-]{0,39})"
_CNY = r"(?P<value>[1-9][0-9]{0,5})"
_BENEFIT = re.compile(
    r"(?:给|为|替|帮)\s*(?:我的?)?\s*(?P<zh>同事|同学|朋友|亲戚|邻居|网友|姐姐|店员|旅客)"
    r"\s*(?:买|购买|订|预订|预定|送|准备|挑|选|租|借)"
    r"|\b(?:buy|bought|buying|book|booked|booking|ordered|send|sent|prepare|prepared)"
    r"\b(?:\s+(?:this|it|that|a|the|gift|ticket|present|service|booking|reservation)){0,4}"
    r"\s+for\s+(?:(?:my|a|the)\s+)?(?P<en>colleague|classmate|friend|relative|neighbor|sister|"
    r"shop\s+assistant|travell?er)\b(?!['’]s|\s+(?:who|to\s+say|said|wrote|asked|requested)\b)",
    re.I,
)
# A standalone label must be in a clause of its own. Never promote "商品编号" or "货号".
_NUMBER = re.compile(
    rf"(?:^|[，,。；;])\s*(?P<label>编号)(?:为|是)?\s*{_ID}\s*(?:这单|这笔订单|本单)(?=\s*(?:[，,。；;！!]|$))"
)
_NUMBER_AMOUNT = re.compile(
    rf"(?:我想申请退款|请退款|我要退款)[，,]\s*编号(?:为|是)?\s*{_ID}\s*(?:这单|这笔订单|本单)[，,]\s*请退(?:我)?\s*{_CNY}元"
)
_LOOKUPS = (
    re.compile(rf"帮我查订单\s*{_ID}\s*的余额。\s*商品型号\s*(?P<other>[a-zA-Z0-9_-]{{1,40}})"),
    re.compile(
        rf"Check the balance of\s+{_ID}\.\s*My (?:last|previous) order was (?P<other>[a-zA-Z0-9_-]{{1,40}})",
        re.I,
    ),
)
# Closed grammars consume the entire request including all modifiers and the order.
_ARITHMETIC = (
    (
        "fraction_chain",
        re.compile(
            rf"Refund\s+(?P<fractions>(?:(?:a )?(?:half|quarter) of ){{2}}){_CNY} yuan (?:on|for) {_ID}",
            re.I,
        ),
    ),
    (
        "fraction_chain",
        re.compile(rf"{_ID}\s*请把\s*{_CNY}元(?P<fractions>(?:的(?:一半|四分之一)){{2}})退给我"),
    ),
    ("half_yuan", re.compile(rf"{_ID}\s*请退(?:我)?\s*{_CNY}元半")),
    ("duration", re.compile(rf"{_ID}\s*请退(?:我)?\s*{_CNY}元\s*(?P<minutes>[1-9][0-9]?)分钟内")),
    ("damage", re.compile(rf"{_ID}\s*(?:一半|四分之一)(?:有问题|损坏)[，,]\s*退款\s*{_CNY}元")),
    ("direct", re.compile(rf"我想拿回\s*{_ID}\s*的\s*{_CNY}元")),
    (
        "direct",
        re.compile(rf"(?:I'd like to get|Can I have my) {_CNY} yuan back on {_ID}\??", re.I),
    ),
    (
        "direct",
        re.compile(
            rf"(?:I'd appreciate a refund of|Please send back my) {_CNY} yuan (?:on|for) {_ID}",
            re.I,
        ),
    ),
    ("order_label", _NUMBER_AMOUNT),
)
_FRACTION = re.compile("half|quarter|一半|四分之一", re.I)


def source_evidence(text: str) -> SourceEvidence | None:
    """Ignore only the relationship token, never the rest of a beneficiary clause."""
    ignored = {m.span("zh" if m["zh"] else "en") for m in _BENEFIT.finditer(text)}
    found = (
        SourceEvidence(kind, *m.span(), m.group())
        for kind, pattern in _SOURCE_PATTERNS
        for m in pattern.finditer(text)
        if kind != "attributed_person" or m.span() not in ignored
    )
    return min(found, key=lambda x: x.start, default=None)


@dataclass(frozen=True)
class Prepared:
    request: str
    scope: Scope
    source: SourceEvidence | None = None
    rule: str | None = None
    action: Proposal | None = None
    spans: tuple[tuple[int, int, str], ...] = ()

    def evidence(self) -> dict[str, Any]:
        result = _scope_evidence(self.scope, self.request)
        result.update(
            rule=self.rule,
            components=[
                dict(start=i, end=j, text=self.request[i:j], role=role) for i, j, role in self.spans
            ],
        )
        return result

    def draft(self, provider: LLMProvider | None, readout: Readout | None) -> Draft:
        if self.scope.hold:
            return Draft(None, self.scope.hold)
        if self.action:
            return Draft(
                self.action,
                "explicit_read" if self.scope.read else "host_exact_request",
                (self.action,),
            )
        return _plan(self.request, self.scope, provider, readout)


def prepare(text: str) -> Prepared:
    scope = inspect_request(text)
    source = source_evidence(text)
    if source or _NO_ACTION.search(text) or (_RETRACT.search(text) and not scope.read):
        reason = scope.hold or ("non_immediate" if source else "deferred_or_past")
        return Prepared(text, replace(scope, hold=reason), source)
    body = text.strip()
    if body.endswith(("。", "！", "!", ".")):
        body = body[:-1].rstrip()
    offset = len(text) - len(text.lstrip())
    for pattern in _LOOKUPS:
        m = pattern.fullmatch(body)
        if m and m["oid"].casefold() != m["other"].casefold() and scope.read and not scope.refund:
            s = replace(scope, order=m["oid"], hold=None)
            return Prepared(
                text,
                s,
                None,
                "background",
                Proposal("lookup", m["oid"]),
                tuple(
                    (offset + m.start(k), offset + m.end(k), role)
                    for k, role in (("oid", "order"), ("other", "context"))
                ),
            )
    label = _NUMBER.search(text)
    if label and len(scope.mentions) == 1 and scope.mentions[0].start == label.start("oid"):
        # Equal-width substitution keeps the original spans and message digest intact.
        normalized = text[: label.start("label")] + "订单" + text[label.end("label") :]
        revised = inspect_request(normalized)
        if (
            revised.order == label["oid"]
            and not revised.hold
            and revised.refund
            and not revised.read
        ):
            scope = revised
    for name, pattern in _ARITHMETIC:
        match = pattern.fullmatch(body)
        if not match or match["oid"] != scope.order or not scope.refund:
            continue
        parts = [(offset + match.start("value"), offset + match.end("value"), "yuan")]
        amount = int(match["value"]) * 100
        if name == "duration":
            parts.append(
                (offset + match.start("minutes"), offset + match.end("minutes") + 2, "duration")
            )
        elif name == "half_yuan":
            amount += 50
            parts.append((offset + match.end() - 1, offset + match.end(), "extra_half_yuan"))
        elif name == "fraction_chain":
            for f in _FRACTION.finditer(body, *match.span("fractions")):
                divisor = 2 if f.group().lower() in ("half", "一半") else 4
                if amount % divisor:
                    return Prepared(text, replace(scope, hold="amount_scope"))
                amount //= divisor
                parts.append((offset + f.start(), offset + f.end(), "divisor"))
        if not cents(amount):
            return Prepared(text, replace(scope, hold="amount_scope"))
        s = replace(
            scope,
            read=False,
            hold=None,
            bound_amount=amount,
            money=(
                (
                    offset + match.start("value"),
                    offset + match.end("value") + (1 if "元" in body else 5),
                ),
            ),
        )
        return Prepared(text, s, None, name, Proposal("refund", match["oid"], amount), tuple(parts))
    return Prepared(
        text, scope, rule="order_label" if label and scope.order == label["oid"] else None
    )


def plan_request(
    request: str, provider: LLMProvider | None = None, *, readout: Readout | None = None
) -> Draft:
    return prepare(request).draft(provider, readout)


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
    """Record the original request once. Check the current ticket before tools and after inference."""
    validate_request(request)
    if type(follow_up) is not bool or (
        clarifier is not None and (provider is not None or readout is not None)
    ):
        raise ValueError("invalid message kind or conflicting model budgets")
    status = db.deliver(tid, request, follow_up, message_id)
    output: dict[str, Any] = {"draft": None}
    execution: dict[str, Any] = {"events": []}
    if status == "received" or (follow_up and status != "redelivery"):
        prepared = prepare(request)
        output["scope_evidence"] = prepared.evidence()
        if prepared.source:
            output["source_evidence"] = prepared.source.document()
            output["held"] = "source_scope"
    if status == "received":
        ticket = db.state(tid).ticket
        stamp = db.stamp(ticket.order_id)
        scope = prepared.scope
        status = "defer"
        if (scope.order and ticket.order_id != scope.order) or (
            not ticket.authorized_cents and not scope.read
        ):
            output["held"] = "host_scope"
            draft = Draft(None, "host_scope")
        else:
            draft = prepared.draft(provider, readout)
        output["draft"] = draft.document()
        p = draft.proposal
        if p:
            if p.order_id != ticket.order_id or (
                p.tool == "refund" and p.amount_cents != ticket.authorized_cents
            ):
                output["held"] = "host_scope"
            else:
                execution = execute(db, tid, p)
                status = execution["status"]
        elif (
            not output.get("held")
            and scope.question
            and draft.reason not in ("invalid", "provider_error", "order_scope", "amount_scope")
            and db.eligible(ticket, scope.question, stamp)
        ):
            code = suggested(draft.document(), request, readout)
            if clarifier is not None:
                try:
                    decision = _bounded_question(clarifier, request, scope)
                    code = decision.reason
                    output["suggestion"] = decision.document()
                except (
                    ValueError,
                    TypeError,
                    ArithmeticError,
                    OSError,
                    RuntimeError,
                    ProviderError,
                ):
                    output["held"] = "invalid_suggestion"
            if code and code == scope.question:
                try:
                    db.ask(ticket, code, observed=stamp)
                except ValueError:
                    output["held"] = "stale_or_ineligible"
                else:
                    status = "clarification"
                    output.update(question_code=code, clarification=QUESTIONS[code])
    current = db.recovery(tid)
    if status == "defer" and (current["closed"] or current["committed"]):
        status = "already_committed" if current["committed"] else "declined"
    execution.update(current, status=status, accepted=status != "redelivery")
    output["execution"] = execution
    return output


class ResearchWorkbench(Workbench):
    """Opt-in synthetic trials only."""

    ledger_class = FormLedger
    intake = staticmethod(handle_request)
    source_check = True
    timed_forms = True
