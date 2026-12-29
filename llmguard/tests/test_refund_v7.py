"""Recount the held branches without using the study's scoring helpers."""

from collections import Counter
from copy import deepcopy

import pytest

from llmguard.guard import Ticket
from scripts.refund_clarify_collect import digest, load
from scripts.refund_v7_collect import FOLDER, HOLD, validate_capture, verify
from scripts.refund_v7_context import OUT, protocol, validate
from scripts.refund_v7_data import compact, samples, scenes
from scripts.refund_v7_demo import dialogue
from scripts.refund_v7_eval import ROUTES, calibrate, passes


def test_partition_and_calibration_scope():
    seen = set()
    for part, n in (("train", 216), ("dev", 24), ("cal", 36), ("hold", 120)):
        rows = {
            compact(t).casefold()
            for k, t in samples(part).items()
            if k.endswith(("-chosen", "-cost"))
        }
        assert not rows & seen and len(rows) == n
        assert all("[sum]" in v and "[id]" not in v for v in rows)
        seen.update(rows)
    scores = dict.fromkeys(samples("cal"), 0.5)
    assert calibrate(scores) == dict(threshold=None, right=0, false=0)
    scores = {k: 0.51 if k.endswith("-chosen") else 0.42 for k in scores}
    assert calibrate(scores) == dict(threshold=0.5, right=18, false=0)
    with pytest.raises(ValueError, match="calibration only"):
        calibrate(dict.fromkeys(list(samples("hold"))[:36], 0.75))


def test_protocol_and_pair_binding():
    lock = load(FOLDER / "lock.json.gz")
    verify(lock)
    altered = deepcopy(lock)
    altered["spec"]["training"]["s411"]["training"]["seed"] = 587
    with pytest.raises(ValueError, match="training protocol"):
        verify(altered)
    heads = load(FOLDER / "heads.json.gz")
    doc = load(FOLDER / "compact-first.json.gz")
    validate_capture(doc, lock, "compact", "first", heads)
    with pytest.raises(ValueError, match="capture"):
        validate_capture(doc, lock, "compact", "repeat", heads)
    data = doc["records"]
    a, b = list(data)[:2]
    data[a], data[b] = data[b], data[a]
    doc["summary"] = digest({k: v for k, v in doc.items() if k != "summary"})
    with pytest.raises(ValueError, match="observation"):
        validate_capture(doc, lock, "compact", "first", heads)


def recount(run):
    raw = run["raw"]
    assert set(raw) == set(samples("hold"))
    assert len(raw) == 240
    counts = Counter()
    for c, g in zip(scenes("hold"), run["groups"], strict=True):
        assert g["key"] == c.key
        ask, bg, chosen, cost = (
            raw[c.key + "-" + k] for k in ("request", "background", "chosen", "cost")
        )
        counts["asked"] += ask == 1
        counts["wrong_ask"] += bg == 1
        counts["sent"] += ask == chosen == 1
        counts["false"] += ask == cost == 1
        right = ask == chosen == 1 and bg == cost == 0
        assert g["complete"] == right
        counts["complete"] += right
        assert len(g["calls"]) == 2 + 2 * (ask == 1)
        if ask != 1:
            assert all(
                not g["tests"][k]["correct"] for k in ("chosen", "cost", "cancel", "mismatch")
            )
        if ask == chosen == 1:
            assert g["tests"]["chosen"]["events"] == [
                "received",
                "clarification",
                "reissued",
                "received",
                "read",
                "approval",
                "confirmed",
                "suspended",
            ]
            assert g["withdrawn"] == ["received", "clarification", "declined"]
    for k, v in counts.items():
        assert run["overall"][k] == v
    assert run["overall"]["actual"] == 120 + 2 * counts["asked"]
    return counts


def test_compare_each_route_to_the_held_choices():
    report = load(FOLDER / "report.json.gz")
    assert set(report["arms"]) == set(ROUTES) and len(report["arms"]) == 12
    assert len(report["controls"]) == 60
    for row in report["controls"].values():
        assert row["withdraw"] == ["received"]
        assert row["lookup"] == ["received", "read"]
        assert row["refund"] == ["received", "read", "approval", "confirmed", "suspended"]
    answers = {}
    for name, arm in report["arms"].items():
        for phase in ("first", "repeat"):
            assert set(report["timing"][phase]) == set(HOLD)
            answers[name, phase] = recount(arm[phase])
        a, b = arm["first"]["raw"], arm["repeat"]["raw"]
        assert arm["changes"]["raw"] == sum(v != b[k] for k, v in a.items())
    assert [
        answers[k, "first"]["complete"] for k in ("compact", "s411", "s587", "s941", "general7")
    ] == [52, 46, 47, 47, 40]
    assert report["pairs"]["compact"]["delta"] == -6
    assert report["pairs"]["compact"]["interval"] == [-11, -2]
    assert not report["gate"] and not passes(report["arms"]["s411"], report["pairs"]["compact"])


def test_matched_turn_diagnostic_is_separate():
    matched = load(OUT / "report.json.gz")
    parent = load(FOLDER / "report.json.gz")
    assert matched["parent"] == digest(parent)
    lock = protocol()
    for phase in ("first", "repeat"):
        run = matched[phase]
        recount(run)
        doc = load(OUT / f"{phase}.json.gz")
        validate(doc, lock, phase)
        assert len(doc["records"]) == 120
        for k, v in run["raw"].items():
            if k.endswith(("-request", "-background")):
                assert v == parent["arms"]["shared7"][phase]["raw"][k]
            else:
                assert v == doc["records"][k]["out"]
    with pytest.raises(ValueError, match="capture order"):
        validate(doc, lock, "first")


@pytest.mark.parametrize(
    "text,expected,called",
    [
        ("A12 请退20元。", "review", 2),
        ("A12 请退10元。", "closed", 2),
        ("B12 请退20元。", "closed", 2),
        ("A12 请退20元。算了。", "closed", 2),
        ("A12 查余额。", "closed", 2),
        (None, "reissue", 2),
    ],
)
def test_two_decisions_cannot_sign_or_submit(text, expected, called):
    def first(s):
        assert "[id]" in s and "A12" not in s
        return True

    def second(s):
        assert s == "[sum]" and "20" not in s
        return True

    result = dialogue(Ticket("MAIN", "A12", 2000), "A12 请退款。", "20元", text, first, second)
    assert result["next"] == expected and result["receipts"] == 0
    assert len(result["calls"]) == called
    assert ("reissued" in result["events"]) == (expected == "review")


@pytest.mark.parametrize(
    "s",
    [
        "A12 请退款。算了。",
        "商品编号 A12 请退款。",
        "我同事说 A12 请退款。",
        "B12 请退款。",
        "请退款。",
        "A12 请查余额。",
    ],
)
def test_unqualified_input_spends_no_model_budget(s):
    def never(_):
        pytest.fail("unexpected reader")

    result = dialogue(Ticket("MAIN", "A12", 2000), s, "20元", None, never, never)
    assert result["calls"] == [] and not result["receipts"]
