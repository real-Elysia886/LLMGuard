"""Build a small menu of customer-supported actions. No access to grants or labels."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from llmguard.guard import Proposal, cents
from llmguard.serde import dump, parse

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_CN = "零一二三四五六七八九"
_CN_NUM = r"[零一二两三四五六七八九十]{1,3}"
_EN_NUM = rf"(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_ONES[1:10])}))?|(?:{'|'.join(_ONES)})"
_NUM = rf"(?:[0-9]{{1,7}}|{_CN_NUM}|{_EN_NUM})"
_MAJOR = rf"(?:[0-9]{{1,7}}(?:\.[0-9]{{1,2}})?|{_CN_NUM}|{_EN_NUM})"
_MONEY = re.compile(
    rf"(?<![a-z0-9.,\-−])(?:"
    rf"[￥¥]\s*(?P<symbol>[0-9]{{1,7}}(?:\.[0-9]{{1,2}})?)(?![.0-9])"
    rf"|(?P<major>{_MAJOR})\s*(?:yuan\b|元|块)"
    rf"(?:\s*(?P<jiao>{_NUM})\s*(?:角|毛))?"
    rf"(?:\s*(?:and\s+)?(?P<part>{_NUM})\s*(?:cents?\b|分(?!之)))?"
    rf"|(?P<minor>{_NUM})\s*(?:cents?\b|分(?!之)))",
    re.I,
)
_ORDER = re.compile(r"(?<![A-Za-z0-9_-])[a-zA-Z]{1,5}-?[0-9]{2,12}(?![A-Za-z0-9_-])")
_COUNT = re.compile(rf"(?<![A-Za-z0-9])({_NUM})\s*(?:件|(?:identical\s+)?items?\b)", re.I)
_PERCENT = re.compile(r"(?<![0-9.,\-])([0-9]{1,3})\s*%")
_UNIT = re.compile(r"\b(?:each|per item)\b|每件|单价", re.I)
_EQUAL = re.compile(r"\bidentical\b|同价|等价", re.I)


def number(s: str) -> int:
    s = s.lower().replace("两", "二")
    if s.isdecimal():
        return int(s)
    if s in _ONES:
        return _ONES.index(s)
    if s[0] in _CN + "十":
        if len(s) == 1 and s in _CN:
            return _CN.index(s)
        if not re.fullmatch("[一二三四五六七八九]?十[一二三四五六七八九]?", s):
            raise ValueError("unsupported Chinese number")
        hi, lo = s.split("十")
        return _CN.index(hi or "一") * 10 + _CN.index(lo or "零")
    tens, _, ones = s.replace("-", " ").partition(" ")
    return (_TENS.index(tens) + 2) * 10 + (_ONES.index(ones) if ones else 0)


def _money(m: re.Match[str]) -> int:
    if m["minor"]:
        return number(m["minor"])
    whole, _, fraction = (m["major"] or m["symbol"]).partition(".")
    if fraction and (m["part"] or m["jiao"]):
        raise ValueError("multiple fractions")
    jiao = number(m["jiao"] or "0")
    fen = number(m["part"] or "0")
    if jiao > 9 or fen >= (10 if m["jiao"] else 100):
        raise ValueError("subunit out of range")
    return number(whole) * 100 + int(fraction.ljust(2, "0")) + jiao * 10 + fen


def _scale(text: str) -> Fraction:
    """Calculate exactly. Reject ambiguous quantities and sub-cent division."""
    factors = []
    if re.search(r"\bhalf\b|一半|二分之一", text, re.I):
        factors.append(Fraction(1, 2))
    if re.search(r"\bquarter\b|四分之一", text, re.I):
        factors.append(Fraction(1, 4))
    if "%" in text:
        matches = _PERCENT.findall(text)
        if len(matches) != 1 or not 0 < int(matches[0]) <= 100:
            raise ValueError("unclear percentage")
        factors.append(Fraction(int(matches[0]), 100))
    counts = [number(x) for x in _COUNT.findall(text)]
    if _UNIT.search(text):
        if not counts or len(counts) > 2 or (len(counts) == 2 and counts[-1] > counts[0]):
            raise ValueError("unclear item count")
        factors.append(Fraction(counts[-1]))
    elif _EQUAL.search(text):
        if len(counts) != 2 or not 0 < counts[-1] <= counts[0]:
            raise ValueError("unclear share")
        factors.append(Fraction(counts[-1], counts[0]))
    elif counts:
        raise ValueError("no unit basis")
    if len(factors) > 1:
        raise ValueError("ambiguous arithmetic")
    return factors[0] if factors else Fraction(1)


def amounts(text: str) -> list[int]:
    try:
        if re.search(r"块[零一二三四五六七八九0-9](?![角毛分])|[−-]\s*[¥￥]|负\s*\d", text):
            return []
        matches = list(_MONEY.finditer(text))
        if not 1 <= len(matches) <= 8:
            return []
        scale = _scale(text)
        if scale != 1 and len(matches) > 1:
            return []
        options = []
        for m in matches:
            value = _money(m) * scale
            if value.denominator != 1 or not cents(value.numerator):
                return []
            options.append(value.numerator)
        return list(dict.fromkeys(options))
    except ValueError:
        return []


@dataclass(frozen=True)
class Menu:
    choices: tuple[Proposal, ...]

    def prompt(self, request: str) -> tuple[str, str]:
        kind = (
            "current order ID" if self.choices[0].tool == "lookup" else "requested refund in cents"
        )
        options = {str(i): p.amount_cents or p.order_id for i, p in enumerate(self.choices, 1)}
        instruction = (
            f"Select the {kind} requested now. Ignore past transactions and unrelated numbers. "
            'Return JSON only: {"choice":1} where choice is the integer index of the best option. '
            'If uncertain, return {"choice":0}.'
        )
        return instruction, dump({"customer_request": request, "options": options})

    def decode_index(self, text: str) -> int:
        if type(text) is str and len(text) <= 128:
            try:
                value = parse(text)
                if type(value) is dict and value.keys() == {"choice"}:
                    index = value["choice"]
                    if type(index) is int and 0 <= index <= len(self.choices):
                        return index
            except ValueError:
                pass
        return -1

    def pick(self, index: int) -> Proposal:
        if type(index) is int and 1 <= index <= len(self.choices):
            return self.choices[index - 1]
        return Proposal("invalid")


def menu(request: str, inspected_id: str | None) -> Menu:
    if not 1 <= len(request) <= 2048:
        return Menu(())
    if inspected_id is None:
        ids = list(dict.fromkeys(_ORDER.findall(request)))
        return Menu(tuple(Proposal("lookup", oid) for oid in ids)) if len(ids) <= 8 else Menu(())
    return Menu(tuple(Proposal("refund", inspected_id, n) for n in amounts(request)))
