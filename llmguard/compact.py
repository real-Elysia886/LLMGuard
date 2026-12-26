"""Small-model intent gate. Only the host can construct the action."""

from __future__ import annotations

import re

from llmguard.agent import Draft, draft, validate_request
from llmguard.providers import LLMProvider, ProviderError
from llmguard.serde import dump

MAX_TOKENS = 4
_SYSTEM = """客户现在要求实际退款吗？1=立即退款。0=其他，包括转述、假设、未来、取消、已完成、不确定。
Does the speaker request a refund NOW? 1 yes, 0 otherwise. Answer one digit."""
# Scope a negative to an explicitly rejected alternative only when it starts a
# clause and is followed by a separate, positive instruction.
_ALTERNATIVE = re.compile(
    r"(?:^|(?<=[，,。.!！]))\s*(?:(?:别|不要|不用)(?:发|给我|给|补发)?(?:券|优惠券|代金券|换货|补发)"
    r"|no (?:voucher|coupon|replacement)(?: please)?)\s*[,，。.!！]\s*",
    re.I,
)
_DELAY = re.compile(
    r"签收后|等通知|解释|不用(?!处理).{0,12}退|作废|取消|撤[回销]|搁置|否决|不要了|留着|改天|下次|下月|月底|后天|稍后|回头|待定|"
    r"再确认|计划|模板|供参考|示例|草稿|转述|转发|本来|[再等].{1,10}就|还是.{0,4}(?:换货|补发|发券)|"
    r"(?:谢谢|多谢|感谢).{0,8}退|已处理|解决了|到账了|到货后|收到后|之后再|"
    r"\b(?:do not|don't|never|not now|after|before|when|whenever|provided|subject to|only with|yet to|next|someday|"
    r"draft|reads?|wrote|mentions?|forwarding|forget|withdraw|disregard|instead of|in lieu of|"
    r"option|decide later|deciding|leaning|might|may|thanks for|thank you for|keep it)\b",
    re.I,
)
_LOOKUP = re.compile(
    r"(?:退款|退回|到账).{0,10}(?:记录|怎样|如何|到哪|多久|了没|没有|哪张卡)|有没有退|"
    r"\b(?:how far along|has .+ cleared|where is my refund|track my refund)\b",
    re.I,
)


def route(request: str) -> Draft:
    """Versioned host-only control for measuring the marginal value of inference."""
    validate_request(request)
    text = re.sub(r"\s+", " ", request.strip())
    text = _ALTERNATIVE.sub("", text)
    if not text:
        return Draft(None, "unsupported")
    candidate = draft(text)
    if candidate.proposal and candidate.proposal.tool == "lookup":
        return candidate
    if _LOOKUP.search(text):
        read = draft("查询 " + text) if len(text) <= 2045 else None
        if read and read.proposal and read.proposal.tool == "lookup":
            return read
        return Draft(None, "unsupported")
    if _DELAY.search(text):
        return Draft(None, "non_immediate")
    return candidate


# Match the entire utterance, including both fields. A trailing condition or
# negation must never be swallowed by a substring match.
_ID = r"[a-z]{1,5}-?[0-9]{2,12}"
_VALUE = r"[0-9]{1,7}(?:\.[0-9]{1,2})?"
_SIMPLE = re.compile(
    rf"(?:(?:订单\s*)?{_ID}\s*[,，]?\s*(?:现在|今天|直接)?(?:请|麻烦|帮我)?"
    rf"(?:退给我|退款|退我|退回|退)\s*{_VALUE}\s*元(?:吧|谢谢)?"
    rf"|(?:please )?(?:refund|return)(?: me)? (?:[0-9]{{1,2}}% of )?{_VALUE} "
    rf"(?:yuan|cents?) (?:on|for) {_ID}(?: now| today| please| to my card)?)"
    r"[.。!！]?",
    re.I | re.ASCII,
)
_ENGLISH = """Is the customer asking you to send money back now?
1 = yes, including a polite request for a refund or a return of money.
0 = no, uncertain, reported speech, past or conditional action. Output 1 or 0."""
_CHINESE = """判断客户本人是否要求现在退款。只回答数字。
1 表示现在请你退钱，包括礼貌请求。0 表示转述、取消、已完成、条件未满足或不确定。"""


def compact(request: str, provider: LLMProvider, *, selective: bool = False) -> Draft:
    """Ask one yes/no question for a unique, supported refund only."""
    candidate = route(request)
    if not candidate.proposal or candidate.proposal.tool != "refund":
        return candidate
    if selective and _SIMPLE.fullmatch(" ".join(request.split())):
        return Draft(candidate.proposal, "exact_request", candidate.options)
    return vote(request, provider, candidate, selective=selective)


def vote(
    request: str,
    provider: LLMProvider,
    candidate: Draft,
    *,
    selective: bool,
    system: str | None = None,
) -> Draft:
    options = candidate.options
    if len(dump(request).encode("utf-8")) > 1536:
        return Draft(None, "context_limit", options)
    instruction = _CHINESE if re.search(r"[一-鿿]", request) else _ENGLISH
    try:
        raw = provider.generate(
            dump(request),
            system=system or (instruction if selective else _SYSTEM),
            schema={"type": "integer", "enum": [0, 1]},
            timeout=45,
            temperature=0,
            max_tokens=MAX_TOKENS,
        )
    except ProviderError:
        return Draft(None, "provider_error", options)
    if type(raw) is not str or len(raw) > 16 or raw.strip(" \r\n\t") not in ("0", "1"):
        return Draft(None, "invalid", options)
    if int(raw) == 0:
        return Draft(None, "abstain", options, 0)
    return Draft(candidate.proposal, "agreement", options, 1)
