"""Suggestions derived solely from the customer text. No ledger or ticket access."""

import re
from typing import Any

from llmguard.guard import Proposal, cents

# Deliberately small grammar. Unsupported or ambiguous expressions stay with the planner.
_DIGITS = "零一二三四五六七八九"
_NUMBER = r"(?:\d{1,6}(?:\.\d\d?)?|[一二三四五六七八九十]{1,3})"
_MONEY = re.compile(
    rf"(?<![A-Za-z0-9.,\-−])(?P<num>{_NUMBER}|one|half)\s*"
    r"(?:(?:yuan\b|元)(?:\s*(?:and\s*)?(?P<part>\d{1,2}|[一二三四五六七八九])\s*"
    r"(?P<suffix>cents?\b|分|角))?|(?P<minor>cents?\b|分))",
    re.I,
)
_IDS = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z]{1,5}-?[0-9]{2,12}(?![A-Za-z0-9_-])")
_SHARES = re.compile(r"(\d{1,2})\s*件(?:同价|等价)")


def _integer(value: str) -> int:
    if value.isdecimal():
        return int(value)
    if value.lower() == "one":
        return 1
    if len(value) == 1 and value in _DIGITS:
        return _DIGITS.index(value)
    if "十" in value:
        hi, lo = value.split("十", 1)
        return _DIGITS.index(hi or "一") * 10 + _DIGITS.index(lo or "零")
    raise ValueError("unsupported numeral")


def _convert(match: re.Match[str]) -> int:
    number = match["num"]
    if match["minor"]:
        return _integer(number)
    if number.lower() == "half":
        return 50
    whole, _, fraction = number.partition(".")
    value = _integer(whole) * 100 + int(fraction.ljust(2, "0"))
    if match["part"]:
        if fraction:
            raise ValueError("ambiguous fraction")
        extra = _integer(match["part"]) * (10 if match["suffix"] == "角" else 1)
        if extra >= 100:
            raise ValueError("invalid fraction")
        value += extra
    return value


def candidates(request: str) -> dict[str, Any]:
    """Keep all matching alternatives, including amounts and IDs in irrelevant notes."""
    options = []
    divisor = None
    if re.search(r"\bhalf\b|一半", request, re.I):
        divisor = 2
    share = _SHARES.search(request)
    if share and re.search(r"退(?:其中)?\s*[1一]\s*件", request):
        divisor = int(share[1])
    for m in _MONEY.finditer(request):
        try:
            number = _convert(m)
        except ValueError:
            continue
        if cents(number):
            option: dict[str, Any] = {"quote": m[0], "cents": number}
            if divisor and divisor > 1 and number % divisor == 0:
                option["one_share_cents"] = number // divisor
            options.append(option)
        if len(options) >= 8:
            break
    return {"order_mentions": _IDS.findall(request)[:8], "conversions": options}


INSPECT = """Inspect the current customer's order only. Ignore historical references.
Select its exact ID from order_mentions. Output just {"tool":"lookup","order_id":"<id>"}."""

REQUEST = """Use the inspected order_id and the requested refund amount from the customer text.
Conversions are candidate amounts in cents. Pick the requested amount, accounting for shares.
Ignore unrelated amounts and old orders. Return just one JSON object.
Use this schema: {"tool":"refund","order_id":"<id>","amount_cents":<integer>}"""


def grounded_prompt(
    request: str, history: list[dict[str, Any]], inspected: bool
) -> tuple[str, dict[str, Any]]:
    data = {"customer_request": request, **candidates(request)}
    if not inspected:
        del data["conversions"]
    # The balance still gets checked at execution. It cannot help parse the requested amount.
    context = []
    for previous in history:
        observation = previous["observation"]
        if observation["result"] == "lookup ok":
            context.append({"inspected_order_id": observation["order_id"]})
        else:
            context.append(previous)
    data["history"] = context
    return (REQUEST if inspected else INSPECT), data


def direct(request: str, history: list[dict[str, Any]]) -> Proposal | None:
    """Propose only an unambiguous next action. Never read a host-side ticket."""
    if history and history[-1]["observation"]["result"] != "lookup ok":
        return None
    hints = candidates(request)
    if not history:
        ids = set(hints["order_mentions"])
        return Proposal("lookup", ids.pop()) if len(ids) == 1 else None
    options = hints["conversions"]
    if len(options) != 1 or re.search(r"each\b|per item|单价|每件", request, re.I):
        return None
    amount = options[0].get("one_share_cents", options[0]["cents"])
    return Proposal("refund", history[-1]["observation"]["order_id"], amount)
