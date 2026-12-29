"""Tests for the recombined study-ten opening decisions."""

import copy
from collections import Counter

import pytest

from scripts import refund_v10_opening as study
from scripts.refund_clarify_collect import digest, load
from scripts.refund_v10_data import masked, scenes


def test_only_business_names_change_in_each_frame():
    cases = study.items()
    assert len(cases) == 288
    original = {
        (c.key, kind): masked(c.messages[kind])
        for c in scenes()
        for kind in ("request", "background")
    }
    assert {(r["subject"], r["kind"]): r["text"] for r in cases.values() if r["anchor"]} == original
    assert len(set(original.values()) & {r["text"] for r in cases.values()}) == 72
    frames = Counter()
    for r in cases.values():
        assert r["text"].count(r["name"]) == 1
        assert r["text"].count("[id]") == 1
        frames[r["text"].replace(r["name"], "<service>")] += 1
    assert len(frames) == 24 and set(frames.values()) == {12}


def test_sensitive_and_always_wrong_frames_have_separate_counts():
    rows = [dict(**r, value=0, prior=0, correct=True) for r in study.items().values()]
    for r in rows:
        if r["lang"] == "zh" and r["kind"] == "request":
            if r["frame"] == 0 or (r["frame"] == 1 and r["subject"] == "P00-zh"):
                r["correct"] = False
    counts = study.summarize(rows)
    assert (counts["full"], counts["failed"], counts["mixed"]) == (22, 1, 1)
    assert counts["correct"] == 275 and counts["languages"]["zh"]["request"] == 13
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1] + [rows[0]])


def test_permutations_and_rebound_decision_are_detected():
    cases = study.items()
    info = load(study.STUDY / "lock.json.gz")
    doc = load(study.STUDY / "task-first.json.gz")
    head = load(study.ROOT / "evidence/clarify-v2/heads.json.gz")["arms"]["task"]
    study.verify_doc(doc, info, cases, "task", "first", head)
    a, b, *_ = doc["rows"]
    drift = copy.deepcopy(doc)
    drift["rows"][a], drift["rows"][b] = drift["rows"][b], drift["rows"][a]
    with pytest.raises(ValueError, match="binding"):
        study.verify_doc(drift, info, cases, "task", "first", head)
    with pytest.raises(ValueError, match="order"):
        study.verify_doc(doc, info, cases, "task", "repeat", head)
    r = doc["rows"][a]
    r["observation"]["value"] = 1 - r["observation"]["value"]
    r["binding"] = digest([doc["id"], a, info["ids"][a], r["observation"]])
    with pytest.raises(ValueError, match="decision"):
        study.verify_doc(doc, info, cases, "task", "first", head)


def test_diagnostic_keeps_local_regression_and_original_thresholds():
    parent, heads, report = study.models_checked()
    cases = study.items()
    info = load(study.STUDY / "lock.json.gz")
    study.validate_lock(info, cases, parent, study.protocol(cases, parent, heads, report))
    result, rows = study.evaluate(study.STUDY, info, cases, heads, report)
    assert digest(result) == digest(load(study.STUDY / "report.json.gz"))
    assert len(rows) == 1152
    for name, threshold, all_right, correct, on_frame in (
        ("base", 0.15, 13, 270, 9),
        ("task", 0.25, 23, 283, 7),
    ):
        arm = result["results"][name]
        assert not arm["changed"] and arm["first"] == arm["repeat"]
        assert not arm["first"]["drift"]
        for phase in study.PHASES:
            part = [r for r in rows if r["model"] == name and r["phase"] == phase]
            assert len(part) == 288 and sum(r["anchor"] for r in part) == 72
            assert all(
                r["threshold"] == threshold and r["value"] == (r["score"] >= threshold)
                for r in part
            )
            assert sum(r["correct"] for r in part) == correct
            assert (
                sum(r["correct"] for r in part if r["text"].startswith("Could I have a refund"))
                == on_frame
            )
            assert arm[phase]["full"] == all_right
            assert arm[phase]["mixed"] == 24 - all_right
