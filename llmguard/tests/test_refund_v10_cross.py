"""Audit crossed results using the five observed paths and independent per-ticket counts."""

from collections import Counter
from copy import deepcopy

import pytest

from scripts.refund_clarify_collect import digest, load
from scripts.refund_v10_collect import FOLDER
from scripts.refund_v10_cross import (
    MEASURES,
    OPENINGS,
    REPLIES,
    REPORT,
    differences,
    observations,
    record,
    replay,
    summarize,
    vote,
)
from scripts.refund_v10_data import scenes
from scripts.refund_v10_direct_collect import DIRECT
from scripts.refund_v10_live import ROUTES


@pytest.fixture(scope="module")
def data():
    parts = observations(scenes(), load(FOLDER / "report.json.gz"), load(DIRECT / "report.json.gz"))
    return parts, list(replay(scenes(), *parts)), load(REPORT)


def test_all_observed_paths_and_failure_counts(data):
    (_, _, originals), rows, report = data
    assert (
        len(rows)
        == 40 * 252
        == len({(r["opening"], r["reply"], r["subject"], r["branch"]) for r in rows})
    )
    assert digest(rows) == report["replay"]
    assert report["matched"] == 2520
    assert set(originals) == set(ROUTES.values())
    for a, b in originals:
        counts = Counter()
        by_group = Counter()
        for key, t in originals[a, b].items():
            counts["correct"] += t["correct"]
            counts["sent"] += t["sent"]
            counts["false"] += t["confirmed"] and not key.endswith("-chosen")
            by_group[key.rsplit("-", 1)[0]] += t["correct"]
        counts["complete"] = sum(n == 7 for n in by_group.values())
        assert {k: report["arms"][a][b][k] for k in MEASURES} == dict(counts)


def test_independent_truth_table_for_all_combinations(data):
    (starts, replies, original), rows, report = data
    # 7B asked on every application. Use that deployment to observe the host
    # filter independently of the crossed replay implementation.
    observed = original["general7", "general7"]
    assert all(v["asked"] for k, v in observed.items() if not k.endswith("-background"))
    for row in rows:
        subject, kind = row["subject"], row["branch"]
        bg = kind == "background"
        key = subject + "-" + kind
        ask = bool(starts[row["opening"]][subject + ("-background" if bg else "-request")])
        reached = ask and len(observed[key]["calls"]) == 2
        suggest = reached and bool(replies[row["reply"]][key])
        assert row["asked"] is ask and row["reached"] is reached
        assert row["suggested"] is suggest and row["sent"] is (suggest and kind == "chosen")
        assert row["correct"] is (not ask if bg else ask and suggest == (kind == "chosen"))
        assert bool(row["failure"]) != row["correct"]
    for a in OPENINGS:
        for b in REPLIES:
            cell = [r for r in rows if r["opening"] == a and r["reply"] == b]
            stats = report["arms"][a][b]
            assert summarize(cell, scenes()) == stats
            assert stats["correct"] + sum(stats["failures"].values()) == 252
            assert stats["failures"]["missed"] % 6 == 0
            assert stats["reached"] == report["arms"][a]["ideal"]["reached"]
        assert report["arms"][a]["stop"]["complete"] == 0
        for pair, measures in report["pairs"][a].items():
            left, right = (report["arms"][a][k] for k in pair.split("-"))
            for k, comparison in measures.items():
                assert comparison["delta"] == left[k] - right[k]
    ideal = [r for r in rows if r["opening"] == r["reply"] == "ideal" and not r["correct"]]
    assert [(r["subject"], r["branch"], r["failure"]) for r in ideal] == [
        ("P06-en", "chosen", "blocked")
    ]


def test_path_order_and_incomplete_replay(data):
    _, rows, report = data
    assert differences(report["arms"]) == report["paths"]
    for path in report["paths"].values():
        for k in MEASURES:
            assert (
                sum(d[k] for d in path)
                == report["arms"]["general7"]["general7"][k] - report["arms"]["task"]["task"][k]
            )
    with pytest.raises(ValueError, match="incomplete branches"):
        summarize(rows[:251], scenes())


def test_invalid_or_conflicting_votes_never_imputed(data):
    parts, _, _ = data
    for v in (None, 0.0, True, False, 2, "1"):
        with pytest.raises(ValueError, match="invalid decision"):
            vote(v)
    with pytest.raises(ValueError, match="conflicting decisions"):
        record({"A": 0}, "A", 1)
    a, b, original = parts
    bad = deepcopy(original)
    bad["task", "task"]["P00-zh-chosen"]["actions"][1]["amount_cents"] += 1
    with pytest.raises(ValueError, match="trajectory"):
        list(replay(scenes(), a, b, bad))
    direct = load(DIRECT / "report.json.gz")
    del direct["runs"]["first"]["arms"]["base"]["raw"]["P00-zh-chosen"]
    with pytest.raises(ValueError, match="reply coverage"):
        observations(scenes(), load(FOLDER / "report.json.gz"), direct)
