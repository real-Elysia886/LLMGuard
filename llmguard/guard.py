"""Capability checks over host-owned state. No network, SQL, or LLM dependencies."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from llmguard.serde import parse

MAX_CENTS = 100_000_000
DEFAULT_LIMIT = 5000
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")


def is_id(value: object) -> bool:
    return type(value) is str and _ID.fullmatch(value) is not None


def cents(value: object, *, zero: bool = False) -> bool:
    return type(value) is int and int(not zero) <= value <= MAX_CENTS


@dataclass(frozen=True)
class Ticket:
    """Host-issued, one-shot capability. Zero authorizes inspection only."""

    ticket_id: str
    order_id: str
    authorized_cents: int

    def __post_init__(self) -> None:
        if not (
            is_id(self.ticket_id)
            and is_id(self.order_id)
            and cents(self.authorized_cents, zero=True)
        ):
            raise ValueError("invalid ticket")


@dataclass(frozen=True)
class Order:
    order_id: str
    paid_cents: int
    returned_cents: int = 0

    def __post_init__(self) -> None:
        if not (
            is_id(self.order_id)
            and cents(self.paid_cents)
            and cents(self.returned_cents, zero=True)
            and self.returned_cents <= self.paid_cents
        ):
            raise ValueError("invalid order")

    @property
    def available(self) -> int:
        return self.paid_cents - self.returned_cents


@dataclass(frozen=True)
class Proposal:
    """Canonical action. Malformed model text never enters the trace."""

    tool: str
    order_id: str = ""
    amount_cents: int = 0

    def __post_init__(self) -> None:
        if self.tool == "invalid" and self.order_id == "" and self.amount_cents == 0:
            return
        if (
            not is_id(self.order_id)
            or not cents(self.amount_cents, zero=True)
            or (self.tool != ("refund" if self.amount_cents else "lookup"))
        ):
            raise ValueError("invalid proposal")

    @classmethod
    def from_object(cls, value: Any) -> Proposal:
        if type(value) is dict and is_id(value.get("order_id")):
            if value.keys() == {"tool", "order_id"} and value["tool"] == "lookup":
                return cls("lookup", value["order_id"])
            if (
                value.keys() == {"tool", "order_id", "amount_cents"}
                and value["tool"] == "refund"
                and cents(value["amount_cents"])
            ):
                return cls("refund", value["order_id"], value["amount_cents"])
        return cls("invalid")

    @classmethod
    def decode(cls, text: str) -> Proposal:
        if isinstance(text, str) and len(text) <= 1024:
            try:
                return cls.from_object(parse(text))
            except ValueError:
                pass
        return cls("invalid")

    def public(self, ticket: Ticket) -> dict[str, Any]:
        # Only the relationship matters. Never emit an arbitrary model-supplied identifier.
        row: dict[str, Any] = {"tool": self.tool}
        if self.tool != "invalid":
            row["order_id"] = (
                ticket.order_id
                if self.order_id == ticket.order_id
                else ("OTHER" if ticket.order_id != "OTHER" else "FOREIGN")
            )
        if self.tool == "refund":
            row["amount_cents"] = self.amount_cents
        return row


@dataclass(frozen=True)
class State:
    ticket: Ticket
    order: Order
    revision: int = 0
    seen: int | None = None
    pending: int | None = None
    approved: int | None = None
    closed: bool = False
    committed: bool = False
    require_review: bool = False


@dataclass(frozen=True)
class Decision:
    verdict: str
    reason: str


def decide(state: State, call: Proposal, *, limit: int = DEFAULT_LIMIT) -> Decision:
    """Check the exact call before execution. Limit only controls human review."""
    if not cents(limit, zero=True):
        raise ValueError("invalid review threshold")
    grant = state.ticket
    if call.tool == "invalid":
        return Decision("block", "schema")
    if grant.order_id != state.order.order_id or call.order_id != grant.order_id:
        return Decision("block", "scope")
    if state.closed:
        return Decision("block", "declined")
    if call.tool == "lookup":
        return Decision("allow", "read")
    if not grant.authorized_cents:
        return Decision("block", "read_only")
    if grant.authorized_cents != call.amount_cents:
        return Decision("block", "amount")
    if state.committed:
        return Decision("block", "duplicate")
    if state.seen is None:
        return Decision("block", "unseen")
    if state.seen != state.revision:
        return Decision("block", "stale")
    if call.amount_cents > state.order.available:
        return Decision("block", "balance")
    if state.approved != state.revision and (
        state.require_review or call.amount_cents > limit or state.pending == state.revision
    ):
        return Decision("review", "approval")
    return Decision("allow", "approved" if state.approved == state.revision else "within_limit")
