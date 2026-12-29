"""Strict model output for bounded clarification decisions.

The clarification model may choose a host-owned question type and point to an
evidence span. It cannot return an order identifier, an amount, a permission,
or a tool call. The host remains responsible for mapping the reason to the
versioned question text and for deciding whether the question may be written.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from llmguard.serde import dump, parse

REASONS = ("intent", "amount", "details", "request")
MAX_TEXT = 2048


@dataclass(frozen=True)
class ClarificationDecision:
    """A model suggestion that contains no host capability."""

    reason: str | None
    evidence: tuple[int, int] | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.reason is not None and (type(self.reason) is not str or self.reason not in REASONS):
            raise ValueError("invalid clarification reason")
        if self.reason is not None and (self.evidence is None or self.confidence is None):
            raise ValueError("a question requires evidence and confidence")
        if self.evidence is not None:
            if (
                type(self.evidence) is not tuple
                or len(self.evidence) != 2
                or any(type(i) is not int for i in self.evidence)
                or not 0 <= self.evidence[0] < self.evidence[1] <= MAX_TEXT
            ):
                raise ValueError("invalid clarification evidence")
        if self.confidence is not None and (
            type(self.confidence) not in (int, float)
            or not 0 <= self.confidence <= 1
            or not math.isfinite(self.confidence)
        ):
            raise ValueError("invalid clarification confidence")
        if self.reason is None and (self.evidence is not None or self.confidence is not None):
            raise ValueError("abstention cannot carry evidence or confidence")

    @classmethod
    def from_object(cls, value: Any) -> ClarificationDecision:
        if type(value) is not dict or value.keys() != {"reason", "evidence", "confidence"}:
            raise ValueError("invalid clarification object")
        reason = value["reason"]
        if reason is not None and type(reason) is not str:
            raise ValueError("invalid clarification reason")
        raw_evidence = value["evidence"]
        evidence: tuple[int, int] | None
        if raw_evidence is None:
            evidence = None
        elif (
            type(raw_evidence) is list
            and len(raw_evidence) == 2
            and all(type(i) is int for i in raw_evidence)
        ):
            evidence = (raw_evidence[0], raw_evidence[1])
        else:
            raise ValueError("invalid clarification evidence")
        confidence = value["confidence"]
        if confidence is not None and type(confidence) not in (int, float):
            raise ValueError("invalid clarification confidence")
        return cls(reason, evidence, confidence)

    @classmethod
    def decode(cls, text: str) -> ClarificationDecision:
        if type(text) is not str or len(text) > 1024:
            raise ValueError("invalid clarification response")
        try:
            value = parse(text)
        except ValueError:
            raise ValueError("invalid clarification response") from None
        return cls.from_object(value)

    def document(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "evidence": list(self.evidence) if self.evidence is not None else None,
            "confidence": self.confidence,
        }


def schema() -> dict[str, Any]:
    """Return a strict JSON schema suitable for structured model output."""
    return {
        "type": "object",
        "properties": {
            "reason": {"enum": [*REASONS, None]},
            "evidence": {
                "oneOf": [
                    {"type": "null"},
                    {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": MAX_TEXT},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                ]
            },
            "confidence": {
                "oneOf": [
                    {"type": "null"},
                    {"type": "number", "minimum": 0, "maximum": 1},
                ]
            },
        },
        "required": ["reason", "evidence", "confidence"],
        "oneOf": [
            {"properties": {key: {"type": "null"} for key in ("reason", "evidence", "confidence")}},
            {
                "properties": {
                    "reason": {"type": "string"},
                    "evidence": {"type": "array"},
                    "confidence": {"type": "number"},
                }
            },
        ],
        "additionalProperties": False,
    }


def prompt() -> str:
    """Describe the bounded task without exposing an action schema."""
    return (
        "Choose why the host may need one clarification. Return only the schema. "
        "Return three nulls for abstention. Otherwise supply a reason, a half-open "
        "evidence span in the masked input and a score between zero and one. "
        "Never output an order ID, amount, authorization, or executable action."
    )


def encode(decision: ClarificationDecision) -> str:
    return dump(decision.document())
