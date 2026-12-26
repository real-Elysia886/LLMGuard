"""Positive evidence for immediate action. Never infer permission from an amount."""

from __future__ import annotations

import re

from llmguard.agent import Draft, draft
from llmguard.compact import _ALTERNATIVE, _SIMPLE, route, vote
from llmguard.guard import Proposal
from llmguard.providers import LLMProvider
from llmguard.selection import _MONEY, _ORDER, amounts, menu

# A finite vocabulary covers order IDs, monetary expressions, direct requests,
# line items and transfer destinations. Residual language is significant.
_WORDS = re.compile(
    r"\b(?:i|want|need|would|like|please|can|could|you|me|my|refund|return|send|back|"
    r"the|an?|of|for|on|to|from|order|id|amount|only|now|today|directly|original|"
    r"card|payment|method|account|delivery|shipping|postage|charge|fee|cost|price|tax|"
    r"installation|and|at|correct|difference|half|quarter|each|items?|per|one|two|three|four|five|exactly)\b|"
    r"请帮我|退给我|退回|退还|退款|退我|退|返还|请|帮我|给我|给|麻烦|劳驾|谢谢|吧|就行|即可|"
    r"从|改为|更正为|那单|我要|现在|今天|立即|直接|只|订单号|订单|单号|这笔|这单|的|把|按|到|至|原路|原卡|银行卡|"
    r"原账户|原账号|原支付方式|运费|邮费|包装费|服务费|手续费|税费|差价|金额|一半|每件|单价|"
    r"[一二两三四五六七八九十\d]+\s*件|\d{1,3}%|[\s，,。.!！?？:：]",
    re.I,
)
_DIRECTIVE = re.compile(
    r"(?:请|麻烦|劳驾|帮我|今天|现在|直接|我要|只)?(?:把.{1,28})?(?:退款|退我|退给我|退回|退还|返还|退一半|退\s*[0-9])|"
    r"\b(?:(?:please |can you |could you )?(?:refund|return)\b|i (?:need|want)\b.+\bback\b)",
    re.I,
)
_STATUS = re.compile(
    r"(?:到账|退[回款]?).{0,20}了[吗没]|\b(?:did|has|was)\b.{0,80}\brefund\b.+\?", re.I
)
_BACKGROUND = re.compile(
    r"不|别|仅|等|没|勿|若|可能|还要|再说|希望以后|取消|曾|示例|假|万一|决定|问题是|提到|说|写|"
    r"\b(?:if|not|no|never|later|future|perhaps|maybe|example|delay|quote|says?|said|told|suggested|event|policy)\b",
    re.I,
)


def _covered(text: str) -> bool:
    # Scan the original string so numeric spans cannot create new word boundaries.
    text = re.sub(
        r"块([一二三四五六七八九1-9])(?![零一二三四五六七八九十0-9角毛分])", r"块\1角", text
    )
    spans = {m.start(): m.end() for m in _ORDER.finditer(text)}
    spans.update({m.start(): m.end() for m in _MONEY.finditer(text)})
    pos = 0
    while pos < len(text):
        if pos in spans:
            pos = spans[pos]
        elif match := _WORDS.match(text, pos):
            pos = match.end()
        else:
            return False
    return True


_PREFIX_ZH = """这段文字是否说明一件已经发生的购物事实？输出一个数字。
1 = 商品损坏、金额有误、包裹到达等已发生的事实。
0 = 其他。包括文案、转述、假设、未来时间和不确定。
包装坏了 → 1
这是例句 → 0"""
_PREFIX_EN = """Classify the fragment. Output one digit.
1 = a fact about an actual purchase, product issue, price or shipment.
0 = other, including a quote, a future date, a condition or uncertainty.
A broken bottle -> 1
An extract from a document -> 0"""


def bounded(
    request: str, provider: LLMProvider | None = None, *, strict: bool = False, prefix: bool = False
) -> Draft:
    """Recognize stand-alone instructions. Escalate extra context to a binary veto."""
    candidate = route(request)
    text = _ALTERNATIVE.sub("", " ".join(request.split()))
    if _STATUS.search(text) and len(text) <= 2045:
        return draft("查询 " + text)
    clauses = re.split(r"[。！？,，;；]|(?<!\d)\.|\.(?!\d)", text.rstrip(".!。！?？"))
    tail = clauses[-1].strip()
    background = " ".join(clauses[:-1])
    if candidate.reason == "ambiguous" and len(clauses) > 1:
        # Allow exactly one *original* candidate grounded in the final clause.
        # This cannot change the order or compute a new amount from partial text.
        ids = menu(text, None).choices
        values = amounts(tail)
        if len(ids) == 1 and len(values) == 1 and _DIRECTIVE.search(tail) and _covered(tail):
            target = Proposal("refund", ids[0].order_id, values[0])
            if target in candidate.options and not _DIRECTIVE.search(background):
                candidate = Draft(target, "focused", (target,))
    if not candidate.proposal or candidate.proposal.tool != "refund":
        return candidate
    options = candidate.options
    if _SIMPLE.fullmatch(text):
        return Draft(candidate.proposal, "exact_request", options)
    if (
        candidate.reason != "focused"
        and _DIRECTIVE.search(text)
        and _covered(text)
        and len(list(_MONEY.finditer(text))) == 1
        and len(menu(text, None).choices) == 1
    ):
        return Draft(candidate.proposal, "supported_request", options)
    # Extra background is eligible only when the final clause is itself an
    # explicit request with a monetary expression. Never discard a suffix.
    if (
        strict
        or len(clauses) < 2
        or not _DIRECTIVE.search(tail)
        or not _covered(tail)
        or not _MONEY.search(tail)
        or _BACKGROUND.search(background)
    ):
        return Draft(None, "unresolved_context", options)
    if provider is None:
        return Draft(candidate.proposal, "context_candidate", options)
    if prefix:
        # A small model tends to match the closing imperative regardless of the
        # preceding context. Remove that clause and identifiers before inference.
        fragment = _ORDER.sub("", background).strip()
        if not fragment:
            return Draft(None, "unresolved_context", options)
        system = _PREFIX_ZH if re.search(r"[一-鿿]", fragment) else _PREFIX_EN
        return vote(fragment, provider, candidate, selective=False, system=system)
    return vote(request, provider, candidate, selective=True)
