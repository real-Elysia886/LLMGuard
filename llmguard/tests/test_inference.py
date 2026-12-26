"""Contracts shared by the small-model gate, replay and interactive demo."""

import copy
import gzip
import json
from pathlib import Path

import pytest

from llmguard.agent import plan_request
from llmguard.benchmark import benchmark
from llmguard.budget import from_verified
from llmguard.contrast import evaluate_intent, examples
from llmguard.dialogue import live_text
from llmguard.guard import Proposal
from llmguard.impact import _simulate, impact
from llmguard.probe import DIM, get_readout
from llmguard.providers import LLMProvider, ProviderError, SingleCall
from llmguard.samples import dataset_sha256, inventory, samples, validate
from llmguard.utterance import candidate, mask, normalize
from llmguard.verify import verify


@pytest.mark.parametrize(
    "body,value",
    [
        ("退五角", 50),
        ("退两块七", 270),
        ("退六角五分", 65),
        ("退七块二毛四分", 724),
        ("每件 8.75 元，请退两件。", 1750),
        ("退 12.34 元的一半。", 617),
        ("was 75 yuan for three identical items. Refund one item now.", 2500),
        ("发来的画被折成两半，请退回 23 元。", 2300),
        ("保修期内同一零件坏了三次，退给我 7.50 元。", 750),
    ],
)
def test_literal_amount_is_independent_of_model(body, value):
    assert candidate(live_text("JY778 " + body, "hybrid")).proposal == Proposal(
        "refund", "JY778", value
    )


@pytest.mark.parametrize(
    "body",
    [
        "请退两元三",
        "退八块二毛三",
        "退十二点五元",
        "退五毛四",
        "退 20 元的七成",
        "退 12.01 元的一半",
        "退 13 元或者 31 元",
        "退 1.995 元",
        "不要退我 23 元",
        "等我同意再退 23 元",
        "JY779 请退 15 元",
        "please refund one hundred and five cents.",
        "Please refund -2 yuan.",
        "退 30 元我不想要了",
    ],
)
def test_uncertain_payment_is_not_sent_for_classification(body):
    gate = get_readout("intent-hybrid")
    assert plan_request("JY778 " + body, None, readout=gate).proposal is None
    assert gate.route == "unused"


class Encoder(LLMProvider):
    def __init__(self, vector):
        self.received = []
        self.vector = vector

    def generate(self, *args, **kwargs):
        pytest.fail("no generation budget")

    def get_name(self):
        return "fixture"

    def embed(self, request):
        self.received.append(request)
        if self.vector is None:
            raise ProviderError("offline")
        return self.vector, 13


@pytest.mark.parametrize(
    "vector", [[], [1] * DIM, [1.0] + [False] * (DIM - 1), [float("nan")] * DIM, None]
)
def test_invalid_encoder_response_cannot_commit(vector):
    raw = Encoder(vector)
    budget = SingleCall(raw)
    gate = get_readout("intent-hybrid")
    r = plan_request("GJ430 送来的伞撑不开。麻烦退回 13.20 元。", budget, readout=gate)
    assert r.reason == "provider_error" and r.proposal is None
    assert raw.received == ["[id] 送来的伞撑不开。麻烦退回 [sum] 。\n"]
    with pytest.raises(ValueError):
        budget.embed("again")


def test_no_calls_for_clear_messages_and_lookups():
    for text in ["A980 请退我 25 元。", "A980 请查一下余额。"]:
        gate = get_readout("intent-hybrid")
        raw = Encoder(None)
        assert plan_request(text, raw, readout=gate).proposal
        assert not raw.received and gate.route == "unused"


def test_release_is_distinct_after_masking():
    from scripts.utterance_features import corpus

    msgs, _, n = corpus()
    assert n == 707
    known = {s.casefold() for s in msgs}
    masked = [mask(normalize(x.text)).casefold() for x in examples("unseen")]
    assert len(set(masked)) == 180 and not known.intersection(masked)
    root = Path(__file__).resolve().parents[2]
    doc = json.loads((root / "evidence/unseen-freeze.json").read_text(encoding="utf8"))
    assert doc["sha256"] == dataset_sha256("unseen")


def test_simulation_cache_preserves_every_outcome():
    shared = {}
    for m in ["intent-host", "intent-pass", "intent-student"]:
        report = evaluate_intent(m, split="contrast")
        assert _simulate(report, shared) == impact(report)


def test_public_benchmark_recomputed_from_ranked_predictions():
    report = benchmark()
    assert len(report["runs"]) == 12 and len(report["test_labels"]) == 3080
    bad = copy.deepcopy(report)
    bad["runs"][2]["metrics"]["top1"] += 1
    with pytest.raises(ValueError):
        verify(bad)
    bad = copy.deepcopy(report)
    bad["runs"][0]["ranked"][0][0] = True
    with pytest.raises(ValueError):
        verify(bad)


def test_bundled_experiments_and_replay():
    all_runs = samples()
    result = next(
        r for r in all_runs if r.get("split") == "unseen" and r["mode"] == "intent-hybrid"
    )
    assert result["metrics"]["correct"] == 141 and result["metrics"]["calls"] == 45
    paired = {r["mode"]: r for r in all_runs if r.get("split") == "unseen"}
    word, vector = paired["intent-student"], paired["intent-linear"]
    points = from_verified(word, vector, result)["points"]
    assert len(points) == 22
    for i, run in [(0, word), (9, result), (-1, vector)]:
        for field, key in [
            ("calls", "calls"),
            ("inputs", "prompt_tokens"),
            ("correct", "correct"),
            ("wrong", "wrong_refunds"),
            ("missed", "missed_refunds"),
        ]:
            assert points[i][field] == run["metrics"][key]
    assert len(points[0]["losses"]) == 5 and len(points[-1]["losses"]) == 8
    bad = copy.deepcopy(result)
    next(x for x in bad["rows"] if x["route"] == "embedding")["route"] = "unused"
    with pytest.raises(ValueError, match="disagree"):
        from_verified(word, vector, bad)
    for key, value in [
        ("score", True),
        ("threshold", -0.01),
        ("tokens", [0, 0]),
        ("feature", "nonsense"),
        ("fragment", "fake"),
    ]:
        bad = copy.deepcopy(result)
        next(x for x in bad["rows"] if x["route"] == "embedding")[key] = value
        with pytest.raises(ValueError):
            verify(bad)
    asset = Path(__file__).resolve().parents[1] / "assets/samples.json.gz"
    entries = json.loads(gzip.decompress(asset.read_bytes()))
    index = inventory(entries)
    entries.pop("unseen-fit05/intent-hybrid.json")
    with pytest.raises(ValueError):
        validate(entries, index)
    with pytest.raises((ValueError, KeyError)):
        validate(entries, inventory(entries))
