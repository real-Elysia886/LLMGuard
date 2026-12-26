"""Guard the interpretation, review budget, and veto boundaries of the research path."""

from __future__ import annotations

import json

import pytest

from llmguard.audit import reconcile
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from scripts.refund_advice import observe, reviewer
from scripts.refund_agent import PHASES, AgentContext, Router
from scripts.refund_agent_data import fresh
from scripts.refund_eval import read
from scripts.refund_inquiries import augmented, holdout, verify
from scripts.refund_intent import contract, probabilities
from scripts.refund_intent_data import ROOT, expansion, stress
from scripts.refund_intent_eval import rank
from scripts.refund_preview import run
from scripts.refund_trial import LOCK


@pytest.fixture(scope="module")
def router():
    return Router(read(LOCK))


@pytest.fixture(scope="module")
def model():
    return reviewer()


def forbidden(*_):
    pytest.fail("a disabled path was called")


def test_both_heldouts_and_every_review_queue_are_reconstructible():
    result = verify()
    assert all(result["gate"].values())
    assert result["change"] == {"inquiry": 3, "test": 1, "previous": 4}
    for name, items, counts in [
        ("inquiry", holdout(), [15, 6, 11, 14]),
        ("test", stress(), [16, 12, 19, 20]),
        ("previous", fresh(), [22, 7, 19, 23]),
    ]:
        group = result["groups"][name]
        assert group["v3"]["wrong"] == 0
        assert [
            group["queues"][k]["covered"] for k in ("margin", "full", "ending", "revised")
        ] == counts
        assert group["queues"]["revised"]["withdrawals"] == 0
        for q in group["queues"].values():
            assert len(set(q["ids"])) == len(q["ids"]) == len(items) // 8
            assert q["covered"] + q["missed_outside"] == group["v3"]["missed"]
        for row in items:
            v = group["predictions"][row.key]
            note = v["advisory"]
            if note["classification"] is None:
                assert note["source"] == "host" and not note["review_pool"]
                continue
            assert note["classification"] == v["revised"]
            ev = note["evidence"]
            assert row.text[ev["start"] : ev["end"]] == ev["quote"]
            assert row.order not in ev["quote"]
            assert sum(v["revised"]["scores"]) == pytest.approx(1.0, abs=1e-7)
            assert note["review_pool"] == (note["action"] == "rank_for_review")


def test_negative_additions_come_only_from_training():
    train = expansion("train")
    new = augmented()
    assert len(new) == 560 and new[: len(train)] == train and len(expansion("dev")) == 128
    assert all(r.key.startswith("ST") and not r.gold for r in new[len(train) :])
    assert len({r.cents for r in holdout()}) == 16


def test_quantity_is_kept_as_a_separate_ambiguous_boundary(router):
    evidence = read(ROOT / "evidence/refund-intent-quantity.json")
    assert set(evidence) == {f"IRZ003-t-{i}" for i in range(3)}
    for key, record in evidence.items():
        assert record["masked"].count("[sum]") == 2
        trace = router.route(record["text"], AgentContext(), forbidden, forbidden)
        assert trace == record["decision"]
        reason = "non_immediate" if key.endswith("-2") else "ambiguous"
        assert trace["reason"] == reason and not trace["keep"] and not trace["calls"]


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("follow", [True, False])
def test_state_precedes_classification_and_evidence(phase, follow, router, model):
    message = "SNZ007 请退还我16元。"
    ctx = AgentContext(phase, follow)
    if phase == "new" and not follow:
        trace = router.route(message, ctx, lambda _: range(25), lambda _: 0.86)
        note = contract(model, message, ctx, trace, router.model["screen"])
        assert note["classification"] is not None
    else:
        trace = router.route(message, ctx, forbidden, forbidden)
        note = contract(None, message, ctx, trace, router.model["screen"])
        assert not note["review_pool"] and note["evidence"] is note["classification"] is None
        assert note["action"] == "defer_to_host"
        with pytest.raises(ValueError, match="intake state"):
            contract(model, message, AgentContext(), trace, router.model["screen"])


@pytest.mark.parametrize("timing", ["encoder", "classifier", "evidence", "unchanged"])
def test_withdrawal_during_either_step_invalidates_review(router, model, tmp_path, timing):
    ticket = Ticket("T", "SNZ007", 1600)
    message = "请将SNZ007 里面多付的洗衣费16元原路退回。"
    count = []
    with Ledger(tmp_path / "t.sqlite") as host, Ledger(tmp_path / "t.sqlite") as worker:
        host.register(ticket, Order("SNZ007", 10000))
        host.receive("T")
        before = host.snapshot(ticket.order_id)

        def interrupt(where):
            count.append(where)
            if where == timing:
                assert host.receive("T", follow_up=True).decision.reason == "suspended"

        class Instrumented:
            def classify(self, text):
                interrupt("classifier")
                assert "SNZ007" not in text and "16" not in text
                return model.classify(text)

            def evidence(self, text, pred):
                interrupt("evidence")
                return model.evidence(text, pred)

        def infer(ids):
            interrupt("encoder")
            return 0.9

        obs = observe(router, Instrumented(), worker, "T", message, lambda _: range(22), infer)
        assert (
            obs["decision"]["keep"]
            and obs["decision"]["calls"] == 1
            and count.count("encoder") == 1
        )
        if timing == "unchanged":
            assert obs["triage"]["action"] == "require_approval" and obs["eligible"]
            assert before == host.snapshot(ticket.order_id)
        else:
            assert obs["stale"] and not obs["eligible"]
            assert obs["advice"] == obs["triage"]["action"] == "discard"
            assert obs["triage"]["classification"] is obs["triage"]["evidence"] is None
            if timing == "encoder":
                assert count == ["encoder"]
        assert reconcile(host, "SNZ007")["receipts"] == []


def test_additional_review_is_never_a_proposal(router, model):
    row = next(r for r in fresh() if r.key == "AVZ004-0")
    with Ledger() as db:
        db.register(Ticket("T", row.order, row.cents), Order(row.order, 10000))
        db.receive("T")
        before = db.snapshot(row.order)
        result = observe(router, model, db, "T", row.message, lambda _: range(32), forbidden)
        assert not result["eligible"] and result["triage"]["review_pool"]
        assert result["triage"]["classification"]["confidence"] > 0.9
        assert result["triage"]["action"] == "rank_for_review"
        assert row.order not in json.dumps(result["triage"])
        assert before == db.snapshot(row.order)


def test_preview_does_not_grant_state_or_access(tmp_path):
    result = run(
        "我确认。",
        "agent-v3",
        tmp_path,
        tmp_path,
        tmp_path,
        True,
        phase="approved_pending_commit",
        follow_up=True,
        explain_intent=True,
    )
    assert result["preview_only"] and result["triage"]["classification"] is None
    assert result["advice"] == "stop" and not result["keep"] and not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        run("请退我20元", "combined", tmp_path, tmp_path, tmp_path, True, explain_intent=True)


def test_queue_tie_break_uses_no_labels_or_ids():
    records = {
        k: dict(masked=s, advisory=dict(review_pool=add), ending=dict(priority=0.8))
        for k, s, add in (("a", "z", True), ("z", "b", True), ("blocked", "a", False))
    }
    assert rank(records, {}, "ending", 1) == ["z"]
    assert rank(dict(reversed(list(records.items()))), {}, "ending", 7) == ["z", "a"]
    assert rank(records, {}, "ending", 0) == []
    with pytest.raises(ValueError):
        rank(records, {}, "ending", True)


@pytest.mark.parametrize(
    "value", ["", "[id] 23 [sum]", "[sum] [sum] [id]", "a" * 361 + "[id] [sum]"]
)
def test_requires_bounded_masked_features(value, model):
    with pytest.raises(ValueError):
        model.classify(value)
    with pytest.raises(ValueError):
        probabilities([0, 1, 2, float("nan")], 0.2)
