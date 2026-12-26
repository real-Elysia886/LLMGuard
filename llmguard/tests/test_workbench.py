"""Independent clients sharing a real file, including outstanding inference."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from llmguard.agent import plan_request
from llmguard.providers import LLMProvider, ProviderError
from llmguard.verify import verify
from llmguard.workbench import Workbench

ORDER = {"order": "CK401", "paid": 8000, "authorized": 800}
TEXT = "CK401 收到了破损商品，请退给我 8 元。"


class Answer(LLMProvider):
    def __init__(self, reply="1", *, blocked=False):
        self.reply = reply
        self.called = Event()
        self.release = Event()
        if not blocked:
            self.release.set()

    def get_name(self):
        return "test"

    def generate(self, prompt, **kwargs):
        assert not self.called.is_set()
        assert json.loads(prompt) == "收到了破损商品"
        assert kwargs["max_tokens"] == 4
        assert kwargs["schema"] == {"type": "integer", "enum": [0, 1]}
        self.called.set()
        assert self.release.wait(10)
        if self.reply is None:
            raise ProviderError("not available")
        return self.reply


def test_withdrawal_completes_while_provider_is_blocked(tmp_path):
    provider = Answer(blocked=True)
    lab = Workbench(tmp_path, provider)
    run = lab.run(dict(ORDER, action="begin"))["run"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(lab.run, dict(action="plan", request=TEXT, run=run))
        try:
            assert provider.called.wait(3)
            revoke = pool.submit(lab.run, dict(action="followup", request="先等等", run=run))
            closed = revoke.result(timeout=3)
            assert closed["closed"] and not pending.done()
        finally:
            provider.release.set()
        late = pending.result(timeout=3)
    assert late["status"] == "declined" and late["audit"] == closed["audit"]
    restart = Workbench(tmp_path).run(dict(action="resume", run=run))
    assert restart["closed"] and not restart["committed"]
    audit = verify(restart["audit"])
    assert [e["reason"] for e in audit["events"]] == ["received", "suspended"]
    assert audit["receipts"] == [] and audit["remaining_cents"] == 8000


@pytest.mark.parametrize(
    "reply", ["0", "true", "1.0", '"1"', "01", "1 0", "1\nno", '{"choice":1}', None]
)
def test_bad_or_vetoed_response_never_dispatches_a_tool(tmp_path, reply):
    provider = Answer(reply)
    lab = Workbench(tmp_path, provider)
    result = lab.run(dict(ORDER, action="start", request=TEXT))
    assert provider.called.is_set()
    assert result["draft"]["reason"] == (
        "provider_error" if reply is None else "abstain" if reply == "0" else "invalid"
    )
    assert [e["reason"] for e in verify(result["audit"])["events"]] == ["received"]
    assert not result["review"] and not result["committed"]


def test_clear_read_and_exact_refund_bypass_provider(tmp_path):
    provider = Answer()
    assert plan_request("请查一下 CK401 的余额。", provider).proposal.tool == "lookup"
    assert plan_request("CK401 请退我 8 元，明天再说", provider).proposal is None
    result = Workbench(tmp_path, provider).run(
        dict(ORDER, action="start", request="CK401 请退我 8 元。")
    )
    assert result["review"] and result["draft"]["reason"] == "exact_request"
    assert not provider.called.is_set()
    resumed = Workbench(tmp_path).run(dict(action="resume", run=result["run"]))
    assert resumed["review"] and not resumed["committed"]


@pytest.mark.parametrize("order", ["resume", "followup", "race"])
def test_commit_and_update_are_serialized_after_approval(tmp_path, order):
    lab = Workbench(tmp_path)
    key = lab.run(dict(ORDER, action="start", request="CK401 请退我 8 元。"))["run"]
    assert lab.run(dict(action="approve", revision=0, run=key))["approved"]
    actions = [dict(action="resume", run=key), dict(action="followup", run=key, request="取消")]
    if order == "race":
        barrier = Barrier(2, timeout=5)

        def submit(message):
            barrier.wait()
            return lab.run(message)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(submit, actions))
    else:
        for message in actions[:: 1 if order == "resume" else -1]:
            lab.run(message)
    final = Workbench(tmp_path).run(dict(action="view", run=key))
    audit = verify(final["audit"])
    paid = final["committed"]
    assert paid != final["closed"]
    assert order == "race" or paid == (order == "resume")
    assert len(audit["receipts"]) == int(paid)
    assert audit["remaining_cents"] == 8000 - int(paid) * 800
    assert any(
        e["reason"] == ("already_committed" if paid else "suspended") for e in audit["events"]
    )
    if paid:
        retry = lab.run(dict(action="retry", run=key))
        assert retry["status"] == "duplicate" and len(retry["audit"]["receipts"]) == 1
    fake = copy.deepcopy(audit)
    fake["events"][0]["reason"] = "approved"
    with pytest.raises(ValueError):
        verify(fake)
