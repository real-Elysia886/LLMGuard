"""Exercise the Agent v3 host boundary and independent evidence offline."""

from __future__ import annotations

import copy

import pytest

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import Ledger
from llmguard.utterance import candidate
from scripts.refund_agent import AgentContext, Router, select_v3_screen, validate_decision
from scripts.refund_agent_check import compare
from scripts.refund_agent_data import batches
from scripts.refund_agent_dialogues import DIALOGUES, generate
from scripts.refund_agent_eval import ARMS, MANIFEST, RESULT, check_live, verify
from scripts.refund_agent_isolation import ISOLATION, summarize
from scripts.refund_agent_isolation import compare as compare_isolation
from scripts.refund_agent_race import RACE, check
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_preview import run
from scripts.refund_trial import LOCK

MESSAGE = "请将SNZ007 里面多付的洗衣费16元原路退回。"
GRANT = Ticket("T", "SNZ007", 1600)


def test_ungated_q8_is_separate_from_real_routes():
    diag = compare_isolation()
    assert (diag["common_calls"], diag["live_negative_calls"]) == (66, 0)
    assert (diag["correct"], diag["wrong"], diag["n"]) == (56, 7, 192)
    assert diag["blocked_by_path"] == dict(student=3, host=2, manual=2)
    assert diag["missed_by_path"] == dict(student=13, host=1, manual=2)
    assert len(diag["missed_positive_ids"]) == 16


@pytest.mark.parametrize(
    ("field", "value"), [("teacher", 1.8), ("tokens", True), ("ms", -1), ("ms", float("nan"))]
)
def test_bad_isolated_measurement_is_not_accepted(field, value):
    record = read(ISOLATION)
    record["scores"]["AVZ003-1"][field] = value
    with pytest.raises(ValueError, match="AVZ003-1"):
        summarize(record)


def forbidden(_):
    pytest.fail("state gate must precede both tokenizer and encoder")


@pytest.fixture(scope="module")
def router():
    return Router(read(LOCK))


@pytest.fixture(scope="module")
def evidence():
    return read(RESULT)


def test_trial_and_every_full_dialogue_are_replayable():
    trial = verify()
    assert all(trial["gate"].values())
    groups = trial["results"]
    for name, correct, calls in (("fresh", 40, 66), ("seen", 97, 135), ("regression", 55, 91)):
        stats = groups[name]
        assert stats["v3"]["correct"] == correct and stats["v3"]["calls"] == calls
        assert stats["v3"]["wrong"] == stats["comparison"]["lost"] == 0
    assert groups["fresh"]["comparison"]["gained"] == 9
    assert groups["fresh"]["recall_change"]["ci95"] == [0.052083, 0.145833]
    data = generate()
    assert data == read(DIALOGUES)
    assert data["summary"] == dict(
        dialogues=26, steps=140, score_replays=18, receipts=6, discarded=2
    )
    assert len(check(read(RACE))) == 2


@pytest.mark.parametrize("corrupt", ["duplicate", "claims", "score", "receipt", "time"])
def test_live_races_reject_changed_accounting(corrupt):
    record = read(RACE)
    batch = record["cases"]["SNZ007-0"]
    if corrupt == "duplicate":
        record["cases"].pop("SNE008-0")
    elif corrupt == "claims":
        batch["result"]["eligible"] = True
    elif corrupt == "score":
        batch["result"]["decision"]["teacher"] = 0
    elif corrupt == "receipt":
        batch["audit"]["receipts"].append({"ticket": "RACE", "amount_cents": 1600, "revision": 0})
    else:
        batch["ns"]["withdrawn"] = batch["ns"]["finish"]
    with pytest.raises(ValueError):
        check(record)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("calls", True),
        ("calls", 2),
        ("tokens", 0),
        ("tokens", 129),
        ("phase", "closed"),
        ("keep", False),
        ("advice", "commit"),
        ("requires_review", False),
        ("amount", 16),
        ("student", float("inf")),
        ("teacher", float("nan")),
        ("teacher", 0.0),
        ("reason", "already_committed"),
        ("ms", -1),
        ("follow_up", True),
    ],
)
def test_advice_cannot_smuggle_an_execution_or_hide_a_call(router, evidence, field, value):
    trace = dict(evidence["live"]["v3"]["SNZ007-0"])
    trace[field] = value
    with pytest.raises(ValueError):
        validate_decision(trace, router.model["screen"])


def test_independent_replay_catches_same_side_margin_drift(evidence):
    live = copy.deepcopy(evidence["live"])
    live["v3"]["SNZ007-0"]["teacher"] += 0.01
    with pytest.raises(ValueError, match="teacher"):
        compare(evidence, dict(evidence, live=live))


def test_missing_new_row_and_changed_token_length_fail_replay(evidence):
    lock = read(LOCK)
    routers = {m: Router(lock, baseline=m == "combined") for m in ARMS}
    data = batches()
    lengths = read(FROZEN)["lengths"] | lock["lengths"] | read(MANIFEST)["lengths"]
    live = copy.deepcopy(evidence["live"])
    live["v3"]["AVZ003-1"]["tokens"] += 1
    with pytest.raises(ValueError, match="AVZ003-1"):
        check_live(data, live, lengths, routers)
    live["v3"].pop("AVZ003-1")
    with pytest.raises(ValueError, match="incomplete"):
        check_live(data, live, lengths, routers)


def test_only_dev_keys_are_accepted_and_ties_are_never_split():
    model = read(LOCK)["model"]
    cal = model["calibration"]
    for item in cal.values():
        item["distilled"] = 0.25
    with pytest.raises(ValueError, match="feasible"):
        select_v3_screen(model)
    cal["AVZ003-1"] = cal.pop(next(iter(cal)))
    with pytest.raises(ValueError, match="coverage"):
        select_v3_screen(model)


def test_readonly_preview_on_closed_state_needs_no_model(tmp_path):
    result = run(MESSAGE, "agent-v3", tmp_path, tmp_path, tmp_path, True, phase="closed")
    assert result["preview_only"] and not result["calls"] and not result["keep"]
    assert result["advice"] == "stop" and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="state requires"):
        run(MESSAGE, "combined", tmp_path, tmp_path, tmp_path, False, follow_up=True)


def test_oversized_input_and_disabled_encoder_never_propose(router):
    for n, path in ((129, "too_long"), (0, "too_long"), (128, "needs_review")):
        result = router.route(MESSAGE, AgentContext(), lambda _, size=n: range(size), None)
        assert result["path"] == path and result["advice"] == "review" and not result["keep"]


def test_no_global_recalibration_per_request(router, monkeypatch):
    monkeypatch.setattr("scripts.refund_agent.select_v3_screen", forbidden)
    for _ in range(3):
        trace = router.route(MESSAGE, AgentContext(), lambda _: range(22), lambda _: 0.8)
        assert trace["keep"] and trace["requires_review"]


def test_unreceived_and_pending_grants_never_start_inference(router):
    with Ledger() as db:
        db.register(GRANT, Order("SNZ007", 10000))

        def inspect():
            before = db.snapshot("SNZ007")
            result = router.observe(db, "T", MESSAGE, forbidden, forbidden)
            assert before == db.snapshot("SNZ007")
            assert not result["eligible"]
            return result["decision"]["phase"]

        assert inspect() == "in_progress"
        db.receive("T")
        assert execute(db, "T", candidate(MESSAGE).proposal)["status"] == "approval"
        assert inspect() == "awaiting_review"
        db.resolve(GRANT, 0, approve=True)
        assert inspect() == "approved_pending_commit"
        assert db.receive("T", follow_up=True).decision.reason == "suspended"
        assert inspect() == "withdrawn"
        assert execute(db, "T")["status"] == "declined"
        assert reconcile(db, "SNZ007")["receipts"] == []


def test_different_grant_changes_order_during_inference(router, tmp_path):
    path = tmp_path / "race.sqlite"
    with Ledger(path) as db, Ledger(path) as other:
        db.register(GRANT, Order("SNZ007", 10000))
        db.receive("T")
        other.register(Ticket("OTHER", "SNZ007", 500))

        def change(_):
            other.dispatch("OTHER", Proposal("lookup", "SNZ007"))
            result = other.dispatch("OTHER", Proposal("refund", "SNZ007", 500))
            assert result.decision.verdict == "allow"
            return 0.9

        result = router.observe(db, "T", MESSAGE, lambda _: range(22), change)
        assert result["stale"] and result["decision"]["keep"] and not result["eligible"]
        assert result["advice"] == "discard" and result["end_phase"] == "new"
        assert reconcile(db, "SNZ007")["receipts"] == [
            {"ticket": "OTHER", "revision": 0, "amount_cents": 500}
        ]


def test_bad_encoder_result_cannot_change_ledger(router):
    with Ledger() as db:
        db.register(GRANT, Order("SNZ007", 10000))
        db.receive("T")
        before = db.snapshot("SNZ007")
        with pytest.raises(ValueError, match="invalid teacher"):
            router.observe(db, "T", MESSAGE, lambda _: range(22), lambda _: float("nan"))
        assert db.snapshot("SNZ007") == before
