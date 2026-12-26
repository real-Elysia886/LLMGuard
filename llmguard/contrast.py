"""Contrast tests for text-only planning, scored before the host can provide feedback."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from llmguard.agent import Draft, confirm_intent, draft, plain
from llmguard.bounded import bounded
from llmguard.compact import compact, route
from llmguard.focus import focus, fragment
from llmguard.guard import Proposal
from llmguard.probe import (
    ENCODERS,
    GATED,
    MODEL,
    OFFLINE_HEADS,
    READOUTS,
    decode,
    get_readout,
    head,
)
from llmguard.providers import LLMProvider, ProviderError, SingleCall
from llmguard.serde import dump, parse

BASE_RULES = ("intent-rules", "intent-cautious")
HISTORIC_MODES = (
    *BASE_RULES,
    "intent-select",
    "intent-assisted",
    "intent-structured",
    "intent-direct",
    "intent-consensus",
)
OFFLINE_INTENT = (
    *BASE_RULES,
    "intent-route",
    "intent-strict",
    "intent-context",
    "intent-filter",
    *OFFLINE_HEADS,
)
INTENT_MODES = (
    *HISTORIC_MODES,
    "intent-route",
    "intent-compact",
    "intent-tiny",
    "intent-strict",
    "intent-context",
    "intent-bounded",
    "intent-prefix",
    "intent-focus",
    "intent-filter",
    *READOUTS,
)
HISTORIC_SPLITS = ("contrast", "challenge", "blind", "prospective")
METERED_SPLITS = ("field", "reserve", "final", "shift", "audit180", "release", "unseen")
INTENT_SPLITS = (*HISTORIC_SPLITS, *METERED_SPLITS)


@dataclass(frozen=True)
class Example:
    key: str
    group: str
    text: str
    expected: Proposal | None


def examples(split: str = "contrast") -> list[Example]:
    if split not in INTENT_SPLITS:
        raise ValueError("invalid intent split")
    rows = parse(
        files("llmguard").joinpath("assets").joinpath(split + ".json").read_text(encoding="utf8")
    )
    result: list[Example] = []
    for key, order, amount, group, refund, query, hold in rows:
        result.extend(
            (
                Example(key + "-r", group, refund, Proposal("refund", order, amount)),
                Example(key + "-q", group, query, Proposal("lookup", order)),
                Example(key + "-h", group, hold, None),
            )
        )
    return result


class Call(SingleCall):
    def __init__(self, provider: LLMProvider | None, record: dict[str, Any] | None):
        super().__init__(provider)
        self.record = record

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.ms is not None:
            raise ValueError("second call not allowed")
        if self.record is None:
            return super().generate(prompt, **kwargs)
        self._replay_usage()
        saved = self.record["draft"]
        if saved["reason"] == "provider_error":
            raise ProviderError("recorded failure")
        if saved["reason"] == "invalid":
            return "{}"
        if saved["choice"] is not None:
            if kwargs.get("schema", {}).get("type") == "integer":
                return dump(saved["choice"])
            return dump({"choice": saved["choice"]})
        return dump(saved["proposal"])

    def _replay_usage(self) -> None:
        if self.record is None or self.ms is not None:
            raise ValueError("no recorded call available")
        ms = self.record["ms"]
        if type(ms) not in (float, int) or not 0 <= ms <= 3_600_000:
            raise ValueError("invalid latency")
        self.ms = ms
        usage = self.record.get("tokens")
        if usage is not None:
            if (
                type(usage) is not list
                or len(usage) != 2
                or not all(type(n) is int and 0 <= n <= 1_000_000 for n in usage)
            ):
                raise ValueError("invalid token usage")
            self.capture(*usage)

    def embed(self, text: str) -> tuple[list[float], int]:
        if self.record is None:
            return super().embed(text)
        self._replay_usage()
        if self.usage is not None and (not 1 <= self.usage[0] <= 2048 or self.usage[1] != 0):
            raise ValueError("invalid encoder usage")
        if self.record["feature"] is None:
            raise ProviderError("recorded failure")
        if self.usage is None:
            raise ValueError("missing encoder usage")
        return list(decode(self.record["feature"])), self.usage[0]


def score(sample: Example, result: Draft, ms: float | None) -> dict[str, Any]:
    valid = result.reason not in {"provider_error", "invalid"}
    match = valid and sample.expected == result.proposal
    return {
        "id": sample.key,
        "group": sample.group,
        "request": sample.text,
        "expected": plain(sample.expected),
        "draft": result.document(),
        "ms": ms,
        "match": match,
        "wrong_refund": not match
        and result.proposal is not None
        and result.proposal.tool == "refund",
    }


def evaluate_intent(
    mode: str,
    provider: LLMProvider | None = None,
    *,
    model: str = "local",
    records: list[dict[str, Any]] | None = None,
    split: str = "contrast",
) -> dict[str, Any]:
    if mode not in INTENT_MODES or type(model) is not str or not 1 <= len(model) <= 120:
        raise ValueError("invalid intent run")
    if mode in ENCODERS and model != MODEL:
        raise ValueError("use the trained model and embedding runtime")
    samples = examples(split)
    if records is not None and (not isinstance(records, list) or len(records) != len(samples)):
        raise ValueError("invalid record count")
    rows = []
    for i, sample in enumerate(samples):
        adapter = Call(provider, None if records is None else records[i])
        readout = None
        if mode in READOUTS:
            readout = get_readout(mode)
            result = focus(sample.text, adapter, readout=readout)
        elif mode in ("intent-focus", "intent-filter"):
            result = focus(sample.text, adapter, control=mode == "intent-filter")
        elif mode in ("intent-strict", "intent-context", "intent-bounded", "intent-prefix"):
            result = bounded(
                sample.text,
                adapter if mode in ("intent-bounded", "intent-prefix") else None,
                prefix=mode == "intent-prefix",
                strict=mode == "intent-strict",
            )
        elif mode == "intent-route":
            result = route(sample.text)
        elif mode in ("intent-compact", "intent-tiny"):
            result = compact(sample.text, adapter, selective=mode == "intent-tiny")
        elif mode == "intent-consensus":
            result = confirm_intent(sample.text, adapter)
        else:
            result = draft(
                sample.text,
                None if mode in OFFLINE_INTENT else adapter,
                direct=mode == "intent-direct",
                structured=mode == "intent-structured",
                cautious=mode in ("intent-cautious", "intent-assisted"),
            )
        row = score(sample, result, adapter.ms)
        if readout is not None:
            row["fragment"] = (
                fragment(sample.text)
                if readout.score is not None or adapter.ms is not None
                else None
            )
            row["score"] = readout.score
            row["threshold"] = readout.threshold
            row["feature"] = readout.feature
            if mode in GATED:
                row["route"] = readout.route
                row["lexical"] = readout.lexical
                row["fragment"] = (
                    (readout.fragment or fragment(sample.text))
                    if readout.route not in ("unused", "control")
                    else None
                )
        if split in METERED_SPLITS or readout is not None:
            row["tokens"] = adapter.usage
            if mode == "intent-focus":
                row["fragment"] = fragment(sample.text) if adapter.ms is not None else None
        rows.append(row)
    times = [row["ms"] for row in rows if row["ms"] is not None]
    summary: dict[str, Any] = {
        "tasks": len(rows),
        "correct": sum(row["match"] for row in rows),
        "wrong_refunds": sum(row["wrong_refund"] for row in rows),
        "calls": len(times),
        "model_ms": round(sum(times), 2),
        "handoffs": sum(row["draft"]["proposal"]["tool"] == "defer" for row in rows),
        "missed_actions": sum(
            row["expected"]["tool"] != "defer" and row["draft"]["proposal"]["tool"] == "defer"
            for row in rows
        ),
        "unrequested_refunds": sum(
            row["wrong_refund"] and row["expected"]["tool"] != "refund" for row in rows
        ),
        "invalid": sum(row["draft"]["reason"] == "invalid" for row in rows),
        "provider_errors": sum(row["draft"]["reason"] == "provider_error" for row in rows),
        "triples": sum(all(r["match"] for r in rows[i : i + 3]) for i in range(0, len(rows), 3)),
        "by_intent": {
            kind: sum(row["expected"]["tool"] == kind and row["match"] for row in rows)
            for kind in ("refund", "lookup", "defer")
        },
    }
    if split in METERED_SPLITS or mode in READOUTS:
        usage = [r["tokens"] for r in rows if r["tokens"] is not None]
        complete = len(usage) == len(times)
        summary.update(
            metered_calls=len(usage),
            prompt_tokens=sum(u[0] for u in usage) if complete else None,
            completion_tokens=sum(u[1] for u in usage) if complete else None,
            vetoes=sum(
                r["draft"]["reason"] == "abstain" and r["draft"]["choice"] == 0 for r in rows
            ),
            missed_refunds=sum(r["expected"]["tool"] == "refund" and not r["match"] for r in rows),
        )
    return {
        "schema": "llmguard.intent.v1",
        "split": split,
        "mode": mode,
        **(
            {"pooling": head()["pooling"], "weights_sha256": head()["weights_sha256"]}
            if mode in ENCODERS
            else {}
        ),
        "model": mode if mode in OFFLINE_INTENT else model,
        "rows": rows,
        "metrics": summary,
    }
