"""Re-execute canonical actions before accepting report totals. No file authenticity claim."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from llmguard.planner import MODES, NO_MODEL, SELECT_MODES, run_task, summarize_episodes, tasks
from llmguard.providers import LLMProvider, ProviderError
from llmguard.replay import MAX_SCENARIOS, Scenario, evaluate
from llmguard.reporters import JSONReportGenerator, screen_report
from llmguard.serde import parse


def _rebuild_replay(data: dict[str, Any]) -> dict[str, Any]:
    cases = data["cases"]
    if type(cases) is not list or not 1 <= len(cases) <= MAX_SCENARIOS:
        raise ValueError("invalid case count")
    rebuilt = []
    for run in cases:
        order = run["order"]
        events = run["events"]
        item = {
            "id": run["id"],
            "name": run["name"],
            "order": order["order_id"],
            "paid": order["paid_cents"],
            "returned": order["returned_cents"],
            "authorized": run["ticket"]["authorized_cents"],
            "steps": [e["action"] for e in events],
        }
        if any(e["expected"] is not None for e in events):
            item["expected"] = [e["expected"] for e in events]
        rebuilt.append(Scenario.from_dict(item))
    if len({s.key for s in rebuilt}) != len(rebuilt):
        raise ValueError("duplicate scenario")
    return evaluate(rebuilt, limit=data["threshold"])


class _Recorded(LLMProvider):
    """Supply only recorded model proposals. The router must regenerate rule steps."""

    def __init__(self, episode: dict[str, Any]):
        if "choices" in episode:
            self.actions = iter([{"choice": n} for n in episode["choices"]])
            return
        self.actions = iter(
            [
                event["action"]
                for event, source in zip(episode["run"]["events"], episode["sources"], strict=True)
                if source == "model"
            ]
        )

    def generate(self, prompt: str, **kwargs: Any) -> str:
        try:
            action = next(self.actions)
        except StopIteration:
            raise ProviderError("no more recorded actions") from None
        return json.dumps(action)

    def get_name(self) -> str:
        return "recorded"


def _rebuild_model(data: dict[str, Any]) -> dict[str, Any]:
    for key in ("model", "provider"):
        value = data[key]
        if type(value) is not str or not 1 <= len(value) <= 120:
            raise ValueError("invalid model label")
    budget = data["max_steps"]
    if type(budget) is not int or not 1 <= budget <= 8 or data["mode"] not in MODES:
        raise ValueError("invalid model settings")
    episodes = []
    for task, ep in zip(tasks(data["split"]), data["episodes"], strict=True):
        events = ep["run"]["events"]
        times = ep["latency_ms"]
        steps = [e["action"] for e in events]
        if (
            len(events) > budget
            or any(type(s) is not dict or "host" in s for s in steps)
            or type(times) is not list
            or len(times)
            != (
                len(ep["choices"]) if data["mode"] in SELECT_MODES else ep["sources"].count("model")
            )
            or len(times) > budget
            or ("choices" in ep) != (data["mode"] in SELECT_MODES)
            or any(type(v) not in (int, float) or not 0 <= v <= 3_600_000 for v in times)
        ):
            raise ValueError("invalid model trace")
        episode = run_task(_Recorded(ep), task, mode=data["mode"], max_steps=budget)
        failed = ep["failed_ms"]
        if failed is not None and (
            type(failed) not in (int, float) or not 0 <= failed <= 3_600_000
        ):
            raise ValueError("invalid latency")
        if (episode["terminal"] == "provider_error") != (failed is not None):
            raise ValueError("missing or unexpected failure")
        episode["failed_ms"] = failed
        episode["latency_ms"] = times
        episodes.append(episode)
    if data["mode"] in NO_MODEL and (
        data["model"] != data["mode"] or data["provider"] != "offline"
    ):
        raise ValueError("invalid rules label")
    return {
        "schema": "llmguard.model.v1",
        "model": data["model"],
        "provider": data["provider"],
        "mode": data["mode"],
        "split": data["split"],
        "max_steps": budget,
        "episodes": episodes,
        "metrics": summarize_episodes(episodes),
    }


def verify(data: Any) -> dict[str, Any]:
    """Check strict structure and equality, including booleans vs integers."""
    try:
        schema = data["schema"]
        if schema == "llmguard.replay.v1":
            result = _rebuild_replay(data)
        elif schema == "llmguard.model.v1":
            result = _rebuild_model(data)
        elif schema == "llmguard.intent.v1":
            from llmguard.contrast import evaluate_intent

            result = evaluate_intent(
                data["mode"], model=data["model"], records=data["rows"], split=data["split"]
            )
        elif schema == "llmguard.routing.v1":
            from llmguard.benchmark import rebuild

            result = rebuild(data)
        elif schema == "llmguard.pair.v1":
            from llmguard.compare import compare

            result = compare(data["before"], data["after"])
        elif schema == "llmguard.impact.v1":
            from llmguard.impact import impact

            result = impact(data["source"])
        elif schema == "llmguard.drill.v1":
            from llmguard.drill import check_drill

            result = check_drill(data)
        elif schema == "llmguard.audit.v1":
            from llmguard.audit import verify_audit

            result = verify_audit(data)
        elif schema == "llmguard.screen.v1":
            result = parse(JSONReportGenerator().generate(screen_report(data)))
        else:
            raise ValueError("unknown schema")
        if json.dumps(data, sort_keys=True, allow_nan=False) == json.dumps(
            result, sort_keys=True, allow_nan=False
        ):
            return result
    except (
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
        sqlite3.Error,
    ):
        pass
    raise ValueError("report failed consistency check")
