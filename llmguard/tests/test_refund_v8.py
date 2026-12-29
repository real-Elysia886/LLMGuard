"""Independently recount the fixed-threshold study and its actual handoffs."""

from collections import Counter
from copy import deepcopy

import pytest

from scripts.refund_clarify_collect import digest, load
from scripts.refund_v7_cases import separation
from scripts.refund_v7_collect import FOLDER
from scripts.refund_v8_collect import DEST, PHASES, READERS, validate, validate_lock
from scripts.refund_v8_data import LABELS, cases
from scripts.refund_v8_eval import replay


def test_first_rank_check_is_descriptive_only():
    arms = load(FOLDER / "report.json.gz")["arms"]
    records = list(separation())
    assert len(records) == 960
    for r in records:
        assert arms[r["reader"]][r["phase"]]["raw"][r["key"]] == r["selected"]
    for arm in ("compact", "s411", "s587", "s941"):
        rows = [r for r in records if r["reader"] == arm and r["phase"] == "first"]
        assert min(r["score"] for r in rows if r["expected"]) > max(
            r["score"] for r in rows if not r["expected"]
        )


def test_holdout_has_no_repeated_visible_answers_and_preserves_ineligible_rows():
    rows = cases()
    assert len({r["visible"].casefold() for r in rows.values()}) == len(rows) == 144
    assert Counter(r["tag"] for r in rows.values() if not r["reachable"]) == {
        "selected": 1,
        "record": 3,
        "undecided": 13,
    }
    assert all(r["visible"].count("[sum]") == 1 for r in rows.values())
    changed = load(DEST / "lock.json.gz")
    changed["spec"]["rows"]["T00-zh-selected"]["tag"] = "record"
    with pytest.raises(ValueError, match="study drift"):
        validate_lock(changed)


@pytest.mark.parametrize("name", ["compact", "general7"])
def test_observation_order_and_binding(name):
    lock = load(DEST / "lock.json.gz")
    first = load(DEST / f"{name}-first.json.gz")
    validate(first, lock, name, "first")
    with pytest.raises(ValueError, match="order"):
        validate(first, lock, name, "repeat")
    data = deepcopy(first)
    a, b = list(data["records"])[:2]
    records = data["records"]
    records[a], records[b] = records[b], records[a]
    data["summary"] = digest({k: v for k, v in data.items() if k != "summary"})
    with pytest.raises(ValueError, match="observation"):
        validate(data, lock, name, "first")


def test_threshold_cannot_bypass_host_and_denominators_are_independent():
    data = load(DEST / "report.json.gz")
    rows = cases()
    assert len(data["runs"]) == 2
    for phase in PHASES:
        runs = data["runs"][phase]
        assert set(runs["timing"]) == set(READERS)
        assert all(t["calls"] == 144 for t in runs["timing"].values())
        for name, run in runs["arms"].items():
            raw = run["raw"]
            assert len(raw) == 144 and set(raw) == set(rows)
            if name.endswith("_zero"):
                assert run["scores"] == runs["arms"][name.removesuffix("_zero")]["scores"]
                assert run["threshold"] == 0
                assert raw == {k: int(v >= 0) for k, v in run["scores"].items()}
            actual = {k: raw[k] if r["reachable"] else 0 for k, r in rows.items()}
            assert run["actual"] == actual
            for k, val in actual.items():
                trace = data["paths"][k + "." + str(raw[k])]
                assert trace["called"] == rows[k]["reachable"]
                assert trace["sent"] == (rows[k]["tag"] == "selected" and val == 1)
                assert ("reissued" in trace["events"]) == trace["sent"]
            for key, choices in (("host", actual), ("model", raw)):
                counts = run[key]
                for label in LABELS:
                    assert counts[label] == sum(
                        v == 1 for k, v in choices.items() if k.endswith("-" + label)
                    )
                assert counts["right"] == sum(
                    v == int(k.endswith("-selected")) for k, v in choices.items()
                )
                passed = [
                    g
                    for g in {k.rsplit("-", 1)[0] for k in rows}
                    if [choices[g + "-" + tag] for tag in LABELS] == [1, 0, 0]
                ]
                assert sorted(passed) == counts["passed"] and len(passed) == counts["complete"]
    assert not data["gate"] and data["pairs"]["s411"]["delta"] == -6
    assert data["pairs"]["s411"]["interval"] == [-14, 2]
    assert all(v == 0 for v in data["changes"].values())


def test_selected_cost_and_stop_are_not_interchangeable():
    rows = cases()
    assert replay(rows["T00-zh-selected"], 1)["sent"]
    assert not replay(rows["T00-zh-record"], 1)["sent"]
    assert not replay(rows["T00-zh-undecided"], None)["confirm"]
    assert not replay(rows["T06-en-selected"], 1)["called"]
