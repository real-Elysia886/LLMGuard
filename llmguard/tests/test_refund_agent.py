"""Agent-aware refund routing keeps lifecycle state outside the model."""

from __future__ import annotations

import copy

import pytest

from scripts.refund_agent import (
    LOCK,
    PHASES,
    AgentContext,
    route_request,
    select_v3_screen,
    v3_model,
    validate_decision,
)
from scripts.refund_eval import read


@pytest.fixture(scope="module")
def lock():
    return read(LOCK)


def test_v3_screen_is_selected_from_dev_with_a_fixed_budget(lock):
    screen = select_v3_screen(lock["model"])
    assert screen["student"] == -0.168883
    assert screen["development_wrong"] == 0
    assert screen["development_calls"] <= screen["development_call_budget"] == 30
    assert screen["selected"] == 32 and screen["positive"] == 27


def test_v3_does_not_mutate_the_frozen_model(lock):
    before = copy.deepcopy(lock["model"])
    result = v3_model(lock["model"])
    assert lock["model"] == before
    assert result["screen"] != before["screen"]
    assert result["student"] == before["student"]


@pytest.mark.parametrize("phase", PHASES[1:])
def test_host_lifecycle_states_skip_inference(lock, phase):
    calls = []

    def infer(ids):
        calls.append(ids)
        raise AssertionError("state gate called Q8")

    result = route_request(
        "SNZ001 请退我 15 元。", AgentContext(phase), lock, lambda _: [151643], infer
    )
    assert result["path"] == "state" and result["calls"] == 0 and not result["keep"]
    assert not calls
    validate_decision(result)


def test_followup_is_host_owned_even_before_model_scoring(lock):
    result = route_request(
        "SNZ001 请退我 15 元。",
        AgentContext("new", follow_up=True),
        lock,
        lambda _: [151643],
        lambda _: pytest.fail("follow-up reached Q8"),
    )
    assert result["reason"] == "withdrawal_precedes_inference"
    validate_decision(result)


def test_new_request_masks_identifiers_and_can_reach_q8(lock):
    seen = []
    tokens = [42, 151643]

    def tokenize(text):
        seen.append(text)
        return tokens

    result = route_request(
        "SNZ001 这袋猫粮破了个小口，给我退15元吧。",
        AgentContext(),
        lock,
        tokenize,
        lambda ids: 1.0,
    )
    assert seen == ["[id] 这袋猫粮破了个小口，给我退 [sum] 吧。"]
    assert result["path"] == "q8" and result["keep"] and result["calls"] == 1
    validate_decision(result)


def test_invalid_decision_budget_is_rejected():
    with pytest.raises(ValueError, match="non-Q8 path"):
        validate_decision(
            {
                "schema": "llmguard.refund.agent-v3",
                "phase": "closed",
                "follow_up": False,
                "path": "state",
                "reason": "closed",
                "keep": False,
                "calls": 1,
                "tokens": 1,
            }
        )
