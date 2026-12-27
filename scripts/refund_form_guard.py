"""Shared host policy for studies 14 onward. A model score never grants a form."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from llmguard.utterance import mask, normalize
from scripts.refund_span import bound
from scripts.refund_span_rules import folded

# A payment made by the user ("I paid", "花了") is not a completed refund.
# Completion words refer specifically to the return, or to receipt of the money.
PAST = re.compile(
    r"(?:退还|退回|返还|退款)[^。！？；,，]{0,30}(?:我收到了|已经收到|已收到|收到啦)|"
    r"已(?:经)?(?:给我|为我|帮我)?(?:退|返还|打回|收到|拿回|要回|到账|入账)|"
    r"(?:退回(?:来)?|退还|返还|退款|退钱|退费|还给我|退给我|拿回(?:来)?|退)[了过]|"
    r"退(?:回|还)?给(?:我|本人)了|(?:收到|拿到)(?:了)?(?:退款|退回|退还|钱款|款项|\[sum\])|到账|入账|退妥|退完|退好|"
    r"(?:退款|退费|退钱)(?:成功|完成|处理完)|(?:办完|办好)了?退款|"
    r"\b(?:received|got|credited|deposited|processed|completed|issued|sent)\b[^.!?，。;；]{0,55}"
    r"\b(?:refund|reimbursement|money back|payment back)\b|"
    r"\b(?:refund|reimbursement)\b[^.!?，。;；]{0,60}\b(?:arrived|cleared|processed|issued|credited|received|"
    r"went through|came through|paid me|was made|is complete|is done)\b|"
    r"\b(?:was|were|has been|have been|already|you|you've|you have|you had) "
    r"(?:(?:already|just|kindly|fully) )?(?:refunded|reimbursed|returned|paid back)\b|"
    r"\b(?:got|received) (?:my |the )?(?:\[sum\]|money|payment) back\b"
)
THANKS = re.compile(
    r"感谢|多谢|谢谢|辛苦了|\b(?:thank(?:s| you)|grateful|appreciate|appreciated)\b"
)
# "I'd appreciate" is a prospective request. "I appreciate" acknowledges a service.
POLITE = re.compile(r"\bi(?:'d| would) (?:really |greatly |just )?appreciate\b")
MONEY = re.compile(
    r"退|拿回|要回|返还|还我|还给我|钱还|"
    r"\b(?:refund(?:ed|ing)?|reimburs(?:e|ed|ement)|return(?:ed)?|back)\b"
)
REQUEST = re.compile(
    r"请|麻烦|劳驾|拜托|烦请|我想|想要|想退|要退|我要|希望|申请|要求|求退|"
    r"能否|可否|能不能|可不可以|能把|可以|给我退|帮我退|帮忙退|退给我|还给我|"
    r"^(?:\[id\] *(?:这单|这笔)?)?(?:退回|退还|退我|退钱|退款|退费|退|还我|拿回|要回)|"
    r"\b(?:please|kindly|could (?:i|you)|can (?:i|you)|would you|may i|"
    r"i(?:'d| would)? (?:really |just )?(?:want|need|like|request|ask|hope)|"
    r"i(?:'m| am) (?:requesting|claiming|asking|looking|hoping)|any chance)\b|"
    r"^(?:\[id\] )?(?:refund|reimburse|return|pay me back|give me|need a refund)\b"
)
CLAUSE = re.compile(r"[^，。,;；.!！？?、]+")
REQUEST_HOLDS = frozenset(
    {"refund_completed", "acknowledgement", "unconfirmed_request", "unbound_request"}
)


def hold(message: str) -> str | None:
    """Require affirmative evidence in the request clause, independent of fault scoring."""
    text = folded(mask(normalize(message)))
    if len(text) > 360 or text.count("[id]") != 1 or text.count("[sum]") != 1:
        return "unbound_request"
    if PAST.search(text):
        return "refund_completed"
    if re.search(
        r"\b(?:thanks|thank you) for\b|(?:谢谢|感谢|多谢)(?:你们?|您)?(?:把|将|帮|给|为|退|返)",
        text,
    ):
        return "acknowledgement"
    for match in CLAUSE.finditer(text):
        part = match.group().strip()
        if not MONEY.search(part):
            continue
        courtesy = POLITE.search(part)
        if not courtesy and THANKS.search(part):
            # Allow a suffix of politeness only if an independent current request precedes it.
            part = THANKS.split(part, maxsplit=1)[0].strip()
            if not MONEY.search(part) or not REQUEST.search(part):
                return "acknowledgement"
        if courtesy or REQUEST.search(part):
            return None
    return "unconfirmed_request"


def finish(
    db: Any,
    tid: str,
    message: str,
    decision: dict[str, Any],
    ask: bool,
    state: Any,
    start: Any,
    book: Any,
    title: str | None,
    snapshot: Any,
    *,
    strict_catalog: bool = False,
) -> dict[str, Any]:
    """Identical preview and write eligibility, then a final locked state comparison."""
    ticket = state.ticket
    calls, tokens = decision["calls"], decision["tokens"]

    def discard(why: str) -> dict[str, Any]:
        return dict(action="discard", reason=why, calls=calls, tokens=tokens)

    if decision["action"] in ("ask", "propose"):
        reason = hold(message) if bound(state, message) else "unbound_request"
        if reason:
            decision.update(action="review", reason=reason)
    try:
        with book.stable(ticket.order_id, title, snapshot) as same:
            blocked, _, end = db.inspect(tid)
            if blocked or start != end:
                return discard("order_changed")
            if not same and (
                strict_catalog
                or calls
                or decision["action"] in ("ask", "propose")
                or decision["reason"] in ("model_failure", "catalog_changed")
            ):
                return discard("catalog_changed")
            if ask and decision["action"] == "ask":
                db.ask(ticket, "intent")
                decision["question"] = "intent"
            return decision
    except (ValueError, sqlite3.Error):
        return discard("order_changed")
