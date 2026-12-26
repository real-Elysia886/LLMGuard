"""Live planner. Admit a background clause only after independent classification."""

from __future__ import annotations

import re

from llmguard.agent import Draft
from llmguard.bounded import bounded
from llmguard.clause import scoped_request
from llmguard.compact import _ALTERNATIVE, vote
from llmguard.intake import prepare
from llmguard.probe import ISOLATED, SCOPED, Readout
from llmguard.providers import LLMProvider, ProviderError
from llmguard.selection import _ORDER

_ZH = """分类。1 是已经发生的订单、商品、价格或物流问题。0 是日期、条件、示范、转述或其他。只返回数字。
发来的是一段话 → 0
实际多收钱了 → 1
物流太慢 → 1
作为范本 → 0
机器有故障 → 1"""
_EN = """Classify this short text. 1 for an actual customer or order issue. 0 for other text, quotes, dates and conditions. Answer with a digit.
A story -> 0
It broke -> 1
I was overcharged -> 1
For reference -> 0
Delivery was slow -> 1"""
_DEFER = re.compile(
    r"原文|内容|材料|文本|例句|模板|练习|演示|摘录|润色|培训|复述|记录|备注|复制|"
    r"以后|之后|[周星期][一二三四五六日天]|[天日]后|届时|倘|的话|方可|一旦|才|再看|"
    r"\b(?:case of|should|upon|only on|as soon as|in the event|on receipt|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|transcript|notes?|faq|illustration|"
    r"practice|practicing|script|wording|purpose[s]?|filled out|reference|training|copy|text)\b",
    re.I,
)


def fragment(request: str) -> str:
    text = _ALTERNATIVE.sub("", " ".join(request.split()))
    clauses = re.split(r"[。！？,，;；]|(?<!\d)\.|\.(?!\d)", text.rstrip(".!。！?？"))
    return _ORDER.sub("", " ".join(clauses[:-1])).strip()


def focus(
    request: str,
    provider: LLMProvider | None,
    *,
    control: bool = False,
    readout: Readout | None = None,
) -> Draft:
    """No model on explicit requests. A missing model cannot approve extra context."""
    from llmguard.utterance import SentenceGate, propose

    if isinstance(readout, SentenceGate):
        return propose(request, provider, readout)
    if readout is not None and readout.mode in ISOLATED:
        candidate = scoped_request(request)
    elif readout is not None and readout.mode in SCOPED:
        candidate = prepare(request)
    else:
        candidate = bounded(request)
    if candidate.reason != "context_candidate":
        return candidate
    background = fragment(request)
    if not background or _DEFER.search(background) or len(background) > 160:
        return Draft(None, "unresolved_context", candidate.options)
    if control:
        return candidate
    if readout is not None:
        try:
            keep = readout.accept(background, provider)
        except ProviderError:
            return Draft(None, "provider_error", candidate.options)
        return Draft(
            candidate.proposal if keep else None,
            "agreement" if keep else "abstain",
            candidate.options,
            int(keep),
        )
    if provider is None:
        return Draft(None, "unresolved_context", candidate.options)
    system = _ZH if re.search(r"[一-鿿]", background) else _EN
    return vote(background, provider, candidate, selective=False, system=system)
