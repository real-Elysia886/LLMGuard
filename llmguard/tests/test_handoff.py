"""Regression checks for archival evidence and the live clarification boundary."""

import hashlib
import json
import statistics
from pathlib import Path

import pytest

from llmguard.audit import reconcile_snapshot
from llmguard.dialogue import live_text, question_code
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.utterance import candidate, parameters
from llmguard.verify import verify

ROOT = Path(__file__).resolve().parents[2]


def evidence(name):
    return json.loads((ROOT / "evidence" / name).read_bytes())


def test_frozen_code_and_readouts_are_intact():
    for path, sha in evidence("unseen-freeze.json")["code"].items():
        assert hashlib.sha256((ROOT / "llmguard" / path).read_bytes()).hexdigest() == sha, path
    assert parameters()["band"] == 0.45


def test_archived_startup_medians_and_calls():
    data = evidence("startup.json")
    assert len(data["rows"]) == 20
    for case in data["cases"]:
        actions = [r["action"] for r in data["rows"] if r["case"] == case]
        assert all(a == actions[0] for a in actions)
        for lazy in (True, False):
            rows = [r for r in data["rows"] if r["case"] == case and r["lazy"] is lazy]
            assert len(rows) == 5
            for row in rows:
                assert (row["request_ms"] is None) == (case == "clear")
                assert (row["startup_ms"] is None) == (case == "clear" and lazy)
            metrics = data["median"][case + ("-lazy" if lazy else "-eager")]
            for key, value in metrics.items():
                vals = [r[key] for r in rows if r[key] is not None]
                assert value == (statistics.median(vals) if vals else None)


def test_stress_evidence_replays():
    race = verify(evidence("stress.json"))["race"]
    assert race["workers"] * race["rounds"] == 800
    assert race["duplicates"] == 799 and len(race["audit"]["receipts"]) == 1


def test_live_noun_normalization_still_requires_a_classifier():
    msg = "JY778 保修期内同一零件坏了三次，退给我 7.50 元。"
    assert candidate(msg).reason == "unsupported"
    assert candidate(live_text(msg, "hybrid")).reason == "check_intent"
    assert live_text(msg, "focus") == msg
    for other in ("JY778 退零件，退款 7.50 元。", msg + "取消退款。", msg + "或 8 元。"):
        assert live_text(other, "hybrid") == other


def test_abstention_question_depends_on_direction_and_context():
    draft = {"proposal": {"tool": "defer"}, "reason": "abstain"}
    assert question_code(draft, "R601 请退 20 元", -0.01) is None
    assert question_code(draft, "R601 请退 20 元", 0.01) == "intent"
    assert question_code(draft, "取消退款。", 0.01) is None
    draft["reason"] = "ambiguous"
    assert question_code(draft, "订单 A231 退款进度？") == "request"
    assert question_code(draft, "Please check my refund status") == "request"
    assert question_code(draft, "订单 A231 请退款。") == "amount"
    draft["reason"] = "provider_error"
    assert question_code(draft, "订单 A231 请退款。") is None


@pytest.mark.parametrize(
    "action",
    [
        [],
        None,
        {"host": "ask", "question": []},
        {"host": "reissue"},
        {"host": "reissue", "next_ticket": []},
    ],
)
def test_malformed_local_journal_raises_value_error(action):
    with Ledger() as db:
        db.register(Ticket("TK1", "GJ430", 1320), Order("GJ430", 10000))
        db.receive("TK1")
        s = db.snapshot("GJ430")
    row = s["events"][0]
    s["events"][0] = (*row[:8], json.dumps(action), row[9])
    with pytest.raises(ValueError):
        reconcile_snapshot(s)
