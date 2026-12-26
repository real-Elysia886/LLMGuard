"""Conservative clause boundaries for customer requests.

Keep the deterministic amount grammar separate from the classifier. The classifier
was trained on one short context. Never merge separate claims and score the result
as if it were a single assertion.
"""

from __future__ import annotations

import re

from llmguard.agent import _NO_READ, Draft, validate_request
from llmguard.bounded import bounded
from llmguard.compact import _ALTERNATIVE
from llmguard.intake import _INDIRECT, _NO_LOOKUP, prepare
from llmguard.selection import _COUNT, _MONEY, _ORDER, menu

_SEPARATOR = re.compile(r"[。！？,，;；!?]|(?<!\d)\.|\.(?!\d)")
_TEMPORAL = re.compile(
    r"[之的]?[时后]$|(?:在|于).{0,10}(?:前|当天|当日)$|以后|后再|届时|到期再|待.{1,12}再|哪天|"
    r"\b(?:by then|on delivery|in the future|in \d+ days|as soon as|prior to|eventually)\b",
    re.I,
)
_NON_ACTION = re.compile(
    r"转交|代发|转贴|抄录|口述|发言|文章|邮件|练习|文字|这[句段行]|被要求|发来(?:的|了)?(?:消息|文字|句子|原话|留言)|转给|"
    r"\b(?:according to|ticket says|e-?mail|sentence|proofreading|translation|translat(?:ing|ed)|rehearsal|passage|"
    r"dialogue|archive[d]?|role[ -]play|feedback|quotation|message from|imaginary)\b",
    re.I,
)
_QUERY = re.compile(
    r"退款.{0,8}(?:进展|情况)|(?:退|可退).{0,10}(?:多久|到了[吗没]|还有多少|还要等)|"
    r"\b(?:balance|amount left|what is left|how much is left)\b[^?!.]{0,48}\bafter (?:my |the )?(?:refund|return)\b",
    re.I,
)
# No open-ended wildcard near the arithmetic operands. All amounts still pass
# through the integer-cent parser and exact rational scale calculation.
_PER_ITEM = re.compile(r"每件\s*<money>\s*[,，。]?\s*(?:请|麻烦|帮我)?退\s*<count>")
_PER_SHARE = re.compile(
    r"(?:was |is )?<money> for <count>[,.] (?:please )?refund <count>(?: now)?",
    re.I,
)
_COLLOQUIAL = re.compile(
    r"(?:请|帮我|麻烦)?退(?:款|我|给我|回)?\s*([零一二两三四五六七八九十0-9]{1,6})块([一二三四五六七八九1-9])"
)


def _quantity(text: str, oid: str) -> Draft | None:
    bare = _ORDER.sub("", text).strip(" .。!！")
    form = _COUNT.sub("<count>", _MONEY.sub("<money>", bare))
    if "<" in text or ">" in text:
        return None
    if _PER_ITEM.fullmatch(form) or (_PER_SHARE.fullmatch(form) and "identical" in bare.lower()):
        options = menu(text, oid).choices
        if len(options) == 1:
            return Draft(options[0], "exact_quantity", options)
        return Draft(None, "unsupported")
    if _COLLOQUIAL.fullmatch(bare):
        options = menu(bare + "角", oid).choices
        if len(options) == 1:
            return Draft(options[0], "exact_quantity", options)
    return None


def scoped_request(message: str) -> Draft:
    validate_request(message)
    text = _ALTERNATIVE.sub("", " ".join(message.split()))
    if len(text) > 2048:
        return Draft(None, "unsupported")
    if not text or _NO_READ.search(text) or _NO_LOOKUP.search(text) or _NON_ACTION.search(text):
        return Draft(None, "non_immediate")
    orders = _ORDER.findall(text)
    if (
        len(orders) == 1
        and _QUERY.search(text)
        and not re.search(
            r'如果|翻译|假设|\b(?:if|unless|translate|imagine)\b|[“”「」"]', text, re.I
        )
    ):
        read = menu(text, None).choices
        return Draft(read[0], "explicit_read", read)
    if _INDIRECT.search(text):
        return Draft(None, "non_immediate")
    candidate = prepare(message)
    if candidate.reason == "corrected_order" or (
        candidate.proposal and candidate.proposal.tool == "lookup"
    ):
        return candidate
    if len(orders) != 1:
        return Draft(None, "ambiguous")
    oid = orders[0]
    exact = _quantity(text, oid)
    if exact is not None:
        return exact
    if any(c in text for c in ("?", "？")) and not candidate.proposal:
        return candidate
    clauses = [x.strip() for x in _SEPARATOR.split(text.rstrip(".!。！?？")) if x.strip()]
    if len(clauses) == 2 and re.fullmatch(
        r"(?:原来|刚才|之前|我)?(?:数字|金额|单号)?(?:写|打|填|输)错了?",
        _ORDER.sub("", clauses[0]).strip(),
    ):
        corrected = re.sub(r"^(?:现)?(?:改为|更正为|应为)", "", clauses[1])
        if corrected != clauses[1] and corrected:
            request = (oid + " " + corrected) if oid in clauses[0] else corrected
            if len(request) <= 2048:
                fresh = bounded(request, strict=True)
                if fresh.proposal and fresh.proposal.order_id == oid:
                    return Draft(fresh.proposal, "corrected_request", fresh.options)
        return Draft(None, "ambiguous")
    if candidate.reason == "context_candidate":
        if len(clauses) != 2 or _TEMPORAL.search(clauses[0]):
            return Draft(None, "context_scope", candidate.options)
        return candidate
    if candidate.proposal or len(clauses) != 2 or _TEMPORAL.search(clauses[0]):
        return candidate
    # Allow a past-tense account of a charge. A negative or competing action in
    # the context must never disappear merely because the tail parses on its own.
    context, tail = clauses
    if not re.search(
        r"多[扣收算]|重复(?:计算|收取|扣)|(?:被|给我)算了|尺寸|色差|型号|材质|过期|破损|零件|已[经]?过了|对不上|被取消了|\b(?:billed|shipped|charged|broken)\b",
        context,
        re.I,
    ):
        return candidate
    if _MONEY.search(context) or re.search(
        r"退|[别勿没若等]|不(?!上)|以后|也许|说|提到|计划|建议|希望|假|应该|\b(?:refund|return|no|never|not|later|before|could|would|when|tomorrow|said|told|might|may)\b",
        context,
        re.I,
    ):
        return candidate
    request = (oid + " " + tail) if oid in context else tail
    if len(request) > 2048:
        return candidate
    independent = bounded(request, strict=True)
    if (
        independent.proposal
        and independent.proposal.tool == "refund"
        and independent.proposal.order_id == oid
    ):
        return Draft(independent.proposal, "context_candidate", independent.options)
    return candidate
