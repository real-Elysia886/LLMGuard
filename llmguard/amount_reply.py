"""A short reply may justify asking for confirmation, never a refund or a grant."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from llmguard.agent import validate_request
from llmguard.guard import Ticket
from llmguard.ledger import QUESTIONS
from llmguard.live import Clarifier
from llmguard.next_host import handle_request
from llmguard.providers import ProviderError
from llmguard.scope import _arithmetic
from llmguard.selection import amounts
from llmguard.session import Ledger
from llmguard.source_guard import inspect_request_next
from llmguard.utterance import _whole_amount, mask, normalize

_LITERAL = re.compile(r"[0-9]{1,6}(?:\.[0-9]{1,2})?\s*(?:元|块|yuan)", re.I)
_EXTRA = re.compile(
    r"[0-9￥¥%％零一二三四五六七八九十半负角毛分折倍？?]|[+\-−*/]|\b(?:half|quarter|per|each|twice|percent|cents?)\b",
    re.I,
)


def candidate(first: str, reply: str, grant: int) -> str | None:
    """Only a single literal amount in a correction-free reply is eligible."""
    validate_request(first)
    scope = inspect_request_next(reply)
    if scope.hold or scope.mentions or scope.read or len(scope.money) != 1:
        return None
    # A bare answer often contains no verb, so the first-turn parser did not
    # necessarily check ranges, approximations or time expressions.
    if _arithmetic(reply, scope.money) != (None, None):
        return None
    start, end = scope.money[0]
    if not _LITERAL.fullmatch(reply[start:end]) or _EXTRA.search(reply[:start] + " " + reply[end:]):
        return None
    if not _whole_amount(reply) or amounts(reply) != [grant] or type(grant) is not int:
        return None
    return f"Customer: {mask(normalize(first))}\nAgent: {QUESTIONS['amount']}\nCustomer: {mask(normalize(reply))}"


@dataclass(frozen=True)
class Advice:
    confirm: bool
    reason: str
    called: bool


@dataclass(frozen=True)
class AmountQuestion:
    """Ephemeral context for one open form. Only the host can issue a successor."""

    ticket: Ticket
    masked: str
    observed: tuple[tuple[Any, ...], ...]

    _once: Lock = field(default_factory=Lock, init=False, compare=False, repr=False)

    @classmethod
    def open(cls, db: Ledger, tid: str, first: str, ask: Clarifier) -> AmountQuestion | None:
        result = handle_request(db, tid, first, clarifier=ask)
        if result.get("question_code") != "amount":
            return None
        with db._write():
            ticket = db.state(tid).ticket
            if db.recovery(tid)["next"] != "reissue":
                return None
            scope = inspect_request_next(first)
            return cls(
                ticket, mask(normalize(scope.planning_text(first))), db.stamp(ticket.order_id)
            )

    def _current(self, db: Ledger) -> bool:
        tid = self.ticket.ticket_id
        return (
            db.stamp(self.ticket.order_id) == self.observed
            and db.state(tid).ticket == self.ticket
            and db.recovery(tid)["next"] == "reissue"
        )

    def review(self, db: Ledger, reply: str, reader: Callable[[str], bool]) -> Advice:
        """Never hold the ledger across inference. A stop retires the waiting form."""
        with db._write():
            if not self._current(db):
                return Advice(False, "stale", False)
        validate_request(reply)
        # One inference budget per ephemeral question. A later cancellation can
        # still consume the waiting form while the first inference is in flight.
        visible = candidate(self.masked, reply, self.ticket.authorized_cents)
        if visible is not None and not self._once.acquire(blocking=False):
            return Advice(False, "already_reviewed", False)
        decision = False
        reason = "scope"
        if visible is not None:
            try:
                value = reader(visible)
                if type(value) is not bool:
                    raise ValueError("binary advice required")
                decision = value
                reason = "confirm" if value else "manual"
            except (ProviderError, ValueError, TypeError, ArithmeticError, OSError, RuntimeError):
                reason = "invalid"
        with db._write():
            if not self._current(db):
                return Advice(False, "stale", visible is not None)
            if not decision:
                db.receive(self.ticket.ticket_id, follow_up=True)
            return Advice(decision, reason, visible is not None)
