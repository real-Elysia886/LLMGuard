"""Independent denominator and lineage checks for the short-answer experiment."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.refund_clarify_collect import load
from scripts.refund_clarify_context import DEST, examples, features, unique_lines
from scripts.refund_clarify_reply_collect import FOLDER, batches, validate
from scripts.refund_clarify_reply_data import branches
from scripts.refund_clarify_reply_eval import passes


def test_held_replies_are_bound_to_their_turn_and_locked_classifier():
    lock = load(FOLDER / "lock.json.gz")
    heads = load(FOLDER / "heads.json.gz")
    first = load(FOLDER / "reply-first.json.gz")
    validate(first, lock, "first", "reply", heads)
    previous = deepcopy(heads)
    previous["arms"]["reply"]["selected"]["threshold"] = 0.12345
    with pytest.raises(ValueError, match="wrong trial"):
        validate(first, lock, "first", "reply", previous)
    with pytest.raises(ValueError, match="wrong trial"):
        validate(first, lock, "repeat", "reply", heads)
    rows = first["records"]
    assert list(reversed(rows)) == [k for k, _ in batches("repeat")]
    a, b = list(rows)[:2]
    rows[a], rows[b] = rows[b], rows[a]
    with pytest.raises(ValueError, match="row drift"):
        validate(first, lock, "first", "reply", heads)


def test_a_missing_question_is_a_whole_chain_failure_even_on_a_stop():
    report = load(FOLDER / "report.json.gz")
    held = branches("hold")
    assert len(held) == 288
    for name, trial in report["arms"].items():
        first = trial["first"]
        rows = first["rows"]
        assert len(rows) == len(held)
        reached = []
        for c, row in zip(held, rows, strict=True):
            assert row["key"] == c.key and c.positive == row["positive"]
            asked = report["opening"][f"{c.group}-{c.lang}-bare"]["asked"]
            assert row["asked"] == asked
            if asked:
                reached.append(row)
            if c.kind in ("cancel", "mismatch"):
                assert not row["candidate"] and not row["model_called"] and not row["confirm"]
            if row["confirm"]:
                assert row["events"][-1] == "approval" and row["cancel"][-1] == "declined"
            assert "approval" not in row["before"] and "read" not in row["before"]
        s = first["overall"]
        assert s["candidates"] == 216 and s["positive"] == 108
        assert s["calls"] == (0 if name in ("stop", "literal") else 216)
        assert s["opening_reached"] == len(reached) < 288
        assert s["end_to_end"] == sum(r["confirm"] == r["positive"] for r in reached)
        assert s["reached_review"] == sum(r["positive"] and r["confirm"] for r in reached)
        assert s["joint_false"] == sum(not r["positive"] and r["confirm"] for r in reached)
        if "repeat" in trial:
            repeat = {r["key"]: r for r in trial["repeat"]["rows"]}
            assert all(
                sum(r[k] != repeat[r["key"]][k] for r in rows) == n
                for k, n in trial["changes"].items()
            )


def test_short_answer_gate_includes_each_language_and_repeat():
    phase = dict(
        overall=dict(invalid=0, unexpected_tools=0),
        by_lang={
            k: dict(positive=36, negative_candidates=36, right=29, false=1)
            for k in ("zh", "en", "mix")
        },
    )
    trial = dict(first=phase, repeat=deepcopy(phase), changes=dict(confirm=0))
    ci = dict(interval=[1, 12])
    assert passes(trial, ci)
    assert not passes(trial, dict(interval=[0, 12]))
    trial["repeat"]["overall"]["invalid"] = 1
    assert not passes(trial, ci)
    trial["repeat"]["overall"]["invalid"] = 0
    trial["changes"]["confirm"] = 1
    assert not passes(trial, ci)
    trial["changes"]["confirm"] = 0
    phase["by_lang"]["zh"]["false"] = 2
    assert not passes(trial, ci)


def test_last_line_control_preserves_each_original_branch():
    held = examples("hold")
    texts = unique_lines(held)
    assert len(held) == 216 and len(texts) == 18
    assert all("[id]" not in t and t.count("[sum]") == 1 and "\n" not in t for t in texts)
    doc = load(DEST / "report.json.gz")
    result = doc["result"]
    assert result["repeated"] == 1 and result["mixed_labels"] == 0
    for arm in result["arms"].values():
        assert [r["key"] for r in arm["rows"]] == [c.key for c, _ in held]
        assert arm["unseen"]["n"] == 204
    data = doc["data"]
    data["reply"][texts[0]] = data["base"][texts[0]]
    with pytest.raises(ValueError, match="vector drift"):
        features(data, texts, doc["identity"])
