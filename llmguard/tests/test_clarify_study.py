"""Check the split, live reader boundary, locked vectors and report accounting offline."""

from __future__ import annotations

import copy
from collections import Counter

import pytest

from llmguard.guard import Ticket
from scripts import refund_clarify_eval as study
from scripts.refund_clarify import LABELS, fit, select
from scripts.refund_clarify_collect import DATA, digest, load, save, sources
from scripts.refund_clarify_demo import HEADS, dialogue
from scripts.refund_clarify_transfer import cases, original


def test_fresh_holdout_is_not_the_old_test_or_fit():
    seen = {c.visible().casefold() for s in ("train", "dev", "hold") for c in original(s)}
    held = cases("hold")
    assert not seen.intersection(c.visible().casefold() for c in held)
    assert len(held) == len({c.key for c in held}) == 432
    assert len({c.group for c in held}) == 12
    for lang in ("zh", "en", "mix"):
        assert Counter(c.expected for c in held if c.lang == lang) == {
            **dict.fromkeys(LABELS, 12),
            "stop": 72,
            "refund": 12,
            "lookup": 12,
        }
    with pytest.raises(ValueError, match="dev only"):
        study.select_threshold(held, [[0] * 5] * len(held), set())


def test_fit_rejects_holdout():
    pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="fit split"):
        fit([cases("hold")[0]], [[1]])


def test_live_lexical_and_independent_reply_grant():
    ticket = Ticket("MAIN", "Q701", 2000)
    result = dialogue("words", ticket, "Q701 请退款。", reply="Q701 请退我20元。", grant=2000)
    assert len(result["calls"]) == 1 and result["calls"][0]["masked"] == "[id] 请退款。"
    assert [t["execution"]["next"] for t in result["turns"]] == ["reissue", "review"]
    assert not result["receipts"] and not result["reply_skipped"]
    complete = dialogue("task", ticket, "Q701 请退我20元。", reply="你好", grant=2000)
    assert not complete["calls"] and complete["reply_skipped"]
    with pytest.raises(ValueError):
        dialogue("words", ticket, "Q701 请退款。", reply="Q701 请退我30元。", grant=3000)
    with pytest.raises(ValueError):
        dialogue("words", ticket, "Q701 请退款。", reply="Q701 请退我20元。")


def test_collected_row_swap_and_reordered_records_fail(tmp_path):
    lock = load(DATA / "lock.json.gz")
    heads = load(DATA / "heads.json.gz")
    assert digest(heads) == HEADS and lock["files"] == sources()
    doc = study.read_rows(DATA, lock, "task", "first", heads)
    a, b, *_ = doc["records"]
    bad = copy.deepcopy(doc)
    bad["records"][a], bad["records"][b] = bad["records"][b], bad["records"][a]
    save(tmp_path / "task-first.json.gz", bad)
    with pytest.raises(ValueError, match="record mismatch"):
        study.read_rows(tmp_path, lock, "task", "first", heads)
    doc["records"][a] = doc["records"].pop(a)
    save(tmp_path / "second" / "task-first.json.gz", doc)
    with pytest.raises(ValueError, match="out-of-order"):
        study.read_rows(tmp_path / "second", lock, "task", "first", heads)


def test_ablation_does_not_change_input_or_threshold():
    evidence = load(DATA / "report.json.gz")
    heads = load(DATA / "heads.json.gz")
    assert evidence["heads"] == digest(heads)
    for arm in study.LEARNED:
        threshold = heads["arms"][arm]["selected"]["threshold"]
        primary = evidence["arms"][arm]
        alternate = evidence["arms"][arm + "_binary"]
        for phase, rows in primary["trials"].items():
            for a, b in zip(rows, alternate["trials"][phase], strict=True):
                assert (a["key"], a["called"], a["scores"]) == (b["key"], b["called"], b["scores"])
                if a["called"]:
                    assert select(a["scores"], threshold) == a["choice"]
                    assert bool(a["choice"]) == bool(b["choice"])
                else:
                    assert a["actual"] == b["actual"]
            totals = primary["summary"][phase]["overall"]
            assert totals["right"] + totals["wrong_field"] + totals["missed"] == 144
            assert totals["negative_turns"] == 4 * totals["right"]
            assert totals["withdrawn"] == sum(r["withdrawn"] for r in rows)
