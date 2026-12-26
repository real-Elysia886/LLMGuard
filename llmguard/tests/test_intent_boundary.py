import copy

import pytest

from llmguard.agent import draft
from llmguard.contrast import evaluate_intent
from llmguard.guard import Proposal
from llmguard.verify import verify


@pytest.mark.parametrize(
    "text",
    [
        "等我说了再退 MX77 19 元。",
        "请别把 MX77 里面的 19 元退回来。",
        "Unless I ask, do not refund MX77 19 yuan.",
        "Refund 19 yuan on MX77 once the parcel arrives.",
        "MX77 退款 19 元申请撤回。",
        "MX77 退款 19 元先\n暂停。",
        "Please refund five hundred and ten cents on MX77.",
        "MX77 昨天退款 19 元，今天收到，谢谢。",
    ],
)
def test_non_immediate_or_unsupported_action_never_needs_a_model(text):
    class FailIfCalled:
        def generate(self, *args, **kwargs):
            pytest.fail("ineligible input reached model")

    assert draft(text, FailIfCalled()).proposal is None


def test_cautious_router_is_versioned_independently_of_baselines():
    old = evaluate_intent("intent-rules", split="challenge")
    current = evaluate_intent("intent-cautious", split="challenge")
    assert old["metrics"]["wrong_refunds"] == 13
    assert current["metrics"]["wrong_refunds"] == 0
    assert current["metrics"]["correct"] > old["metrics"]["correct"]
    assert verify(current) == current
    fake = copy.deepcopy(current)
    fake["rows"][0]["request"] = "new request"
    with pytest.raises(ValueError):
        verify(fake)


def test_spoken_subunit_and_status_lookup():
    assert draft("MX77 退我十块五。").proposal == Proposal("refund", "MX77", 1050)
    assert draft("MX77 退款打到哪里，到账了吗？").proposal == Proposal("lookup", "MX77")
