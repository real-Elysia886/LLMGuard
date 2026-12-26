"""Typed grounding and abstaining classification of a redacted customer message.

The trained heads may keep or veto one literal refund. They cannot pick an order,
resolve a monetary ambiguity, turn a lookup into a refund or write to the ledger.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
import struct
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from typing import Any

from llmguard.agent import _NO_READ, Draft, validate_request
from llmguard.agent import _STOP as _DENIED
from llmguard.clause import scoped_request
from llmguard.guard import Proposal
from llmguard.intake import _NO_LOOKUP
from llmguard.probe import DIM, SENTENCES, WEIGHT_ID, Readout, decode, encode
from llmguard.providers import LLMProvider, ProviderError
from llmguard.selection import _MONEY, _ORDER, amounts, menu
from llmguard.serde import parse

TRAIN_SPLITS = (
    "contrast",
    "challenge",
    "blind",
    "prospective",
    "field",
    "reserve",
    "final",
    "shift",
)
CALIBRATION = "audit180"
BUCKETS = 8192
# Currency and identifiers are only placeholders to the classifiers.
_NUMBER = re.compile(r"[0-9０-９]+(?:[.,][0-9０-９]+)*")
_TOKEN = re.compile(r"[a-z]+(?:['’][a-z]+)?|[一-鿿]|[^\s]", re.I)


def mask(text: str) -> str:
    text = _ORDER.sub(" [id] ", text)
    text = _MONEY.sub(" [sum] ", text)
    return " ".join(_NUMBER.sub("#", text).split())


def bag(s: str) -> dict[int, float]:
    """Fixed-size sparse vocabulary. No salt or Python hash seed dependence."""
    text = "^" + s.casefold() + "$"
    words = _TOKEN.findall(text)
    grams = ["w" + w for w in words] + [
        "p" + a + " " + b for a, b in zip(words, words[1:], strict=False)
    ]
    grams.extend(text[i : i + n] for n in range(2, 5) for i in range(len(text) - n + 1))
    counts = Counter(binascii.crc32(k.encode()) % BUCKETS for k in grams)
    norm = math.sqrt(sum(n * n for n in counts.values()))
    return {k: n / norm for k, n in counts.items()}


@lru_cache(maxsize=1)
def parameters() -> dict[str, Any]:
    p = parse(
        files("llmguard").joinpath("assets").joinpath("utterance.json").read_text(encoding="utf8")
    )
    if (
        p["schema"] != "llmguard.utterance.v1"
        or p["weights_sha256"] != WEIGHT_ID
        or p["pooling"] != "mean"
        or p["splits"] != list(TRAIN_SPLITS)
        or p["dev"] != CALIBRATION
    ):
        raise ValueError("incorrect sentence head")
    return dict(p)


@lru_cache(maxsize=4)
def unpack(value: str, dim: int) -> tuple[int, ...]:
    raw = base64.b64decode(value, validate=True)
    if len(raw) != dim:
        raise ValueError("invalid head length")
    return struct.unpack(f"<{dim}b", raw)


def margin(params: dict[str, Any], x: dict[int, float] | tuple[float, ...]) -> float:
    sparse = isinstance(x, dict)
    w = unpack(params["weights"], BUCKETS if sparse else DIM)
    pairs = x.items() if isinstance(x, dict) else enumerate(x)
    return round(sum(v * w[i] for i, v in pairs) * params["scale"] + params["bias"], 6)


class SentenceGate(Readout):
    def __init__(self, mode: str):
        if mode not in SENTENCES:
            raise ValueError("unknown planner")
        self.mode = mode
        self.route = "unused"
        self.lexical: float | None = None
        self.score: float | None = None
        self.fragment: str | None = None
        self.feature: str | None = None
        self.threshold: float = parameters()["write_threshold"]
        self.band = parameters()["band"]

    def accept(self, text: str, provider: LLMProvider | None) -> bool:
        if self.route != "unused":
            raise ValueError("gate already used")
        p = parameters()
        self.fragment = mask(text)
        if self.mode in ("intent-host", "intent-pass"):
            self.route = "control"
            self.fragment = None
            return self.mode == "intent-pass"
        if self.mode != "intent-linear":
            self.lexical = margin(p["words"], bag(self.fragment))
            if self.mode == "intent-student" or abs(self.lexical) >= self.band:
                self.route = "lexical"
                self.score = self.lexical
                self.threshold = self.band
                return self.score >= self.threshold
        self.route = "embedding"
        if provider is None:
            raise ProviderError("missing encoder")
        vector, n = provider.embed(self.fragment + "\n")
        try:
            if type(n) is not int or not 1 <= n <= 2048:
                raise ValueError("invalid token count")
            self.feature = encode(vector)
        except ValueError:
            raise ProviderError("invalid feature") from None
        self.score = margin(p["vector"], decode(self.feature))
        return self.score >= self.threshold


# Scope rules apply to all three controls before either fit can be consulted.
# Explicit imperatives and exact quantities are handled locally. An unrecognized
# conditional, mixed instruction or uncertain amount has no write permission.
_STOP = re.compile(
    r"取消|作废|撤[回销]|先放|先别|别退|别动|先不|无需|不用|不要|不想|不需要|不打算|不[是再]要|"
    r"[待若或]|要是|万一|尚未|还没|等[我到你他]|届时|当天|明[天日]|下[周月次个星]|[以之到]后|一会|过[几两]|"
    r"条件|情况[下时]|未来|打算|变成|当成|计划|假如|假设|如果|一旦|除非|的时候|才退|再退|暂[时缓停]|"
    r"已(?:经)?退|已经解决|已收[到款]|考虑|拿不准|不确定|要不要|说过|提过|转交|供参考|只是|[别他]人|不是我|留言|"
    r"原本|曾经|上次退|不少于|一旦|就退|配音|剧本|台本|旁白|政策|是不是|否决|留在|转[达述发贴]|[示范用举]例|原[文话]|文章|剧本|台词|练习|示范|假定|引[用文]|翻译|摘录|草稿|模板|文案|改写|"
    r"这[句条段]|误发|润色|帮我写|备忘|抄[录写下]|当我没说|[“”「」『』\x22:：]|"
    r"\b(?:do not|don['’]t|not (?:now|yet|to|asking|sure)|no refund|never (?:return|refund)|stop|hold|withdraw|"
    r"cancel(?:led)?|maybe|future|tomorrow|next|later|after|prior to|if|provided|unless|when|whenever|until|once|"
    r"subject to|take back|pending|agreement|in (?:a|\d+|one|two|three|four|five) (?:days?|weeks?|months?|hours?)|"
    r"on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|in (?:january|february|march|april|may|june|july|"
    r"august|september|october|november|december)|end of|decide|might|may|either|or|policy|only with|keep|already|"
    r"instead of|rather than refunding|suppos(?:e|ing)|imagine|assum(?:e|ing)|hypothetical|example|sample|scenario|"
    r"statement|feedback|wrote|said|says|quote|quoted|article|translate|translation|read aloud|script|practice|"
    r"training|forwarded|archived|rehearsal|proofreading|role play|"
    r"voiceover|theatre|workshop|tutorial|sentence|original message|old request|change my mind|how would|read this|would like to know)\b",
    re.I,
)
_READ_MORE = re.compile(
    r"退(?:款|回)?.{0,9}(?:什么时候|啥时候|何时|哪天|多久|到哪|了多少|了没|到账[了]?[吗没])|"
    r"\b(?:have i (?:had|received)|where[ '’]s|how (?:long|much)|what happened to)\b.{0,60}\brefund(?:s|ed)?\b",
    re.I,
)
_WRITE = re.compile(
    r"退(?:款|回|还|给|我|掉|钱)?|返还|还给我|\b(?:refund|return|send back|back)\b", re.I
)
_MIXED = re.compile(
    r"[+−/]|(?<![A-Za-z])-\s*(?:[0-9]|[¥￥])|负|[一二两三四五六七八九十][百千万亿]|\b(?:hundred|thousand|million|dollars?|euros?)\b|[$€]",
    re.I,
)
_SHORT = re.compile(r"块([一二三四五六七八九1-9])(?![0-9零一二三四五六七八九十角毛分.])")
_MINOR = re.compile(
    r"(?<![0-9零一二两三四五六七八九十块元])([一二两三四五六七八九1-9])([角毛])(?:([一二两三四五六七八九1-9])分)?"
)


def normalize(text: str) -> str:
    """Convert only complete colloquial subunits. Decline bare ambiguous digits."""
    text = _SHORT.sub(r"块\1角", text)
    if "元" not in text and "块" not in text:
        text = _MINOR.sub(lambda m: "零元" + m.group(), text)
    return text


_BOUNDARY = re.compile(r"[0-9零一二两三四五六七八九十百千万亿点角毛分.]+$")
_TRAILING = re.compile(r"^\s*(?:[0-9零一二两三四五六七八九十百千万亿点角毛元块]|[.][0-9])")
_SCALE = re.compile(
    r"[零一二两三四五六七八九十0-9][成折]|[百分千]之|[零一二两三四五六七八九十0-9]倍|\b(?:thirds?|fifths?|percent|double|twice as much|times)\b",
    re.I,
)


def _whole_amount(text: str) -> bool:
    spans = list(_MONEY.finditer(text))
    if len(spans) != 1:
        return False
    m = spans[0]
    prefix = _ORDER.sub("", text[: m.start()]).rstrip()
    suffix = text[m.end() :]
    if _BOUNDARY.search(prefix) or _TRAILING.match(suffix):
        return False
    if _SCALE.search(text.replace("二分之一", "").replace("四分之一", "")):
        return False
    if re.search(r"(?:百分之|[零一二两三四五六七八九十]+点|[0-9]+[.,][0-9]{3})", text):
        return False
    return True


def candidate(message: str) -> Draft:
    from llmguard.compact import _ALTERNATIVE

    validate_request(message)
    text = " ".join(message.split())
    host = scoped_request(text)
    if host.reason == "corrected_order":
        return host
    ids = menu(text, None).choices
    if len(ids) != 1 or _NO_READ.search(text) or _NO_LOOKUP.search(text):
        return Draft(None, "ambiguous")
    oid = ids[0].order_id
    normalized = _ALTERNATIVE.sub("", text)
    # A query about an earlier refund cannot nominate a new payment. Conversely
    # "keep it as my balance" is an alternative instruction, not a lookup.
    if re.search(
        r"留在|当[作成]?余额|(?:改|转)成|存入|打算|\b(?:store credit|take back|keep my)\b",
        text,
        re.I,
    ):
        return Draft(None, "non_immediate")
    if host.proposal and host.proposal.tool == "lookup":
        return host
    if _READ_MORE.search(text) and not re.search(
        r"如果|假设|翻译|引用|\b(?:if|unless|translate|imagine)\b|[“”「」\x22]", text, re.I
    ):
        return Draft(ids[0], "explicit_read", ids)
    if (
        len(text) > 360
        or not _WRITE.search(text)
        or _STOP.search(normalized)
        or _DENIED.search(normalized)
    ):
        return Draft(None, "non_immediate")
    if _MIXED.search(_ORDER.sub("", text)) or len(_ORDER.findall(text)) != 1:
        return Draft(None, "unsupported")
    money = normalize(text)
    if not _whole_amount(money):
        return Draft(None, "ambiguous")
    prices = amounts(money)
    if len(prices) != 1:
        return Draft(None, "unsupported")
    proposal = Proposal("refund", oid, prices[0])
    if host.proposal == proposal and host.reason not in ("context_candidate", "model", "agreement"):
        return host
    # Even a high classifier margin cannot choose between conflicting numbers.
    rest = _MONEY.sub(" ", _ORDER.sub("", money))
    if re.search(r"[0-9]+|(?:角|毛|分|元|块|万)|\b(?:yuan|cents?)\b", rest, re.I):
        return Draft(None, "ambiguous")
    # Normalizing a supported spoken subunit must agree with the same host
    # grammar. No second classifier call is necessary in this case.
    if money != text:
        exact = scoped_request(money)
        if exact.proposal == proposal and exact.reason in ("supported_request", "exact_request"):
            return exact
    return Draft(proposal, "check_intent", (proposal,))


def propose(message: str, provider: LLMProvider | None, gate: SentenceGate) -> Draft:
    source = candidate(message)
    if source.reason != "check_intent":
        return source
    try:
        keep = gate.accept(normalize(message), provider)
    except ProviderError:
        return Draft(None, "provider_error", source.options)
    return Draft(
        source.proposal if keep else None,
        "agreement" if keep else "abstain",
        source.options,
        int(keep),
    )
