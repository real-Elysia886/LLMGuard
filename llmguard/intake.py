"""Versioned host checks for the adaptive planner, before classifier inference."""

from __future__ import annotations

import re

from llmguard.agent import _IGNORED_ORDER, _NO_READ, Draft, validate_request
from llmguard.bounded import bounded
from llmguard.selection import _ORDER, menu

# A quotation or a pending prerequisite cannot justify an action.
_INDIRECT = re.compile(
    r"如果|假如|假设|假定|一旦|除非|等我|倘若|到时候|届时|条件|设想|尚未|再决定|拟定|举例|代为转达|"
    r'转述|引用|剧本|台词|原文|例子|文案|翻译|范例|练习|示范|[“”「」"]|'
    r"\b(?:if|unless|subject to|once|upon|after|whenever|hypothetical|example|sample|pretend|"
    r"quote|quoted|translate|script|practice|training|forwarded|suppose|provided that|in case)\b",
    re.I,
)
_NO_LOOKUP = re.compile(
    r"(?:别|勿|无需|不用|不要)(?:给我|再|帮我)?(?:看|翻|显示|查询|确认)|"
    r"\b(?:do not|don['’]t|never|avoid|skip|no need to)\s+(?:show|track|search|review|read|verify)\b",
    re.I,
)
_READ = re.compile(
    r"可退(?:的)?(?:款项|金额|钱数|额度)|还剩(?:余)?(?:下)?多[少大]|还能(?:退|返还)多少|"
    r"(?:查|看|确认)[^，,。！？!?；;]{0,20}(?:退过|退了|退款|剩下|还剩|明细|记录|到账|order status)|"
    r"退款.{0,12}(?:明细|完成了[吗没]|到哪里|成功[了]?[吗没]|到[了]?[吗没])|"
    r"\b(?:show|view|see|display|list|track|find|read)\b[^,.;?!]{0,56}\b(?:refunds?|history|details|status)\b|"
    r"\b(?:is|are|did|has|have)\b.{0,32}\brefunds?\b.{0,48}\b(?:complete[d]?|approved|processed|clear(?:ed)?|posted|arrived|pending|through)\b|"
    r"\b(?:refundable amount|refund history|refund status|money left|amount left)\b",
    re.I,
)


def prepare(message: str) -> Draft:
    """Only a self-contained instruction can survive an order correction."""
    validate_request(message)
    text = " ".join(message.split())
    if _INDIRECT.search(text) or _NO_LOOKUP.search(text) or _NO_READ.search(text):
        return Draft(None, "non_immediate")
    ids = menu(text, None).choices
    parts = re.split(r"[。！,，;；]|(?<!\d)\.|\.(?!\d)", text, maxsplit=1)
    if len(parts) == 2 and _IGNORED_ORDER.fullmatch(parts[0].strip()):
        # Neither an omitted order nor the very order just excluded is eligible.
        if len(ids) == 2 and len(_ORDER.findall(text)) == 2:
            independent = bounded(parts[1].strip(), strict=True)
            if (
                independent.proposal
                and independent.proposal.order_id == ids[1].order_id
                and ids[0].order_id.casefold() != ids[1].order_id.casefold()
            ):
                return Draft(independent.proposal, "corrected_order", independent.options)
        return Draft(None, "ambiguous")
    if _READ.search(text):
        if len(ids) != 1:
            return Draft(None, "ambiguous")
        return Draft(ids[0], "explicit_read", ids)
    return bounded(message)
