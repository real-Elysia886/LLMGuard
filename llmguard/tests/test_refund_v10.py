"""Check the actual resident-service study independently from its summary functions."""

from collections import Counter
from copy import deepcopy
from math import ceil
from statistics import median

import pytest

from scripts.refund_clarify_collect import load
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v9_samples import LABELS
from scripts.refund_v10_cases import compact, flatten, matched_replies
from scripts.refund_v10_collect import FOLDER, inputs, readers, replay, verify_lock
from scripts.refund_v10_data import masked, order, scenes, validate
from scripts.refund_v10_demo import fresh, recorded
from scripts.refund_v10_live import PHASES, ROUTES, ticket


def test_new_prompts_and_order_are_independent_of_output():
    lock = load(FOLDER / "lock.json.gz")
    verify_lock(lock)
    assert lock["spec"]["cases"] == validate()
    assert len(set(inputs().values())) == 216
    assert order("first") == order("repeat")[::-1]
    assert len(set((c.key, k) for c, k in order("first"))) == 252
    head = load(FOLDER / "head.json.gz")
    assert head["selected"] == dict(threshold=0.2, right=13, false=0)
    assert len(head["scores"]) == 72 and head["dev"] == 44
    assert len(head["head"]["ask"]) == 1024
    lock["ids"].pop(next(iter(lock["ids"])))
    with pytest.raises(ValueError, match="input order"):
        verify_lock(lock)


@pytest.mark.parametrize("decision", [0, 1, None, True])
def test_host_never_treats_a_raw_decision_as_authorization(decision):
    c = scenes()[0]
    for k in BRANCHES:
        trace = ticket(c, k, lambda *_: decision)
        good = type(decision) is int and decision == 1
        assert trace["sent"] == (k == "chosen" and good)
        assert bool(trace["actions"]) == trace["sent"]
        assert trace["asked"] == good
        if k in ("cancel", "mismatch", "background"):
            assert len(trace["calls"]) == 1 and not trace["confirmed"]
        if k == "chosen" and good:
            assert trace["events"][-2:] == ["confirmed", "suspended"]
        else:
            assert "reissued" not in trace["events"]


def test_replay_is_sensitive_to_turn_text_value_timing_and_actions():
    lock = load(FOLDER / "lock.json.gz")
    heads = readers(FOLDER, lock)
    data = load(FOLDER / "shared-first.json.gz")
    c = scenes()[0]
    row = data["rows"][c.key + "-chosen"]

    def check_row(r):
        return replay(c, "chosen", ROUTES["shared"], heads, lock, r)

    assert check_row(row)["sent"]
    for field, value in [("model", "base"), ("visible", "different"), ("value", 0), ("ms", -1)]:
        other = deepcopy(row)
        other["calls"][1][field] = value
        with pytest.raises(ValueError):
            check_row(other)
    for what in ("timing", "action", "missing", "extra"):
        other = deepcopy(row)
        if what == "timing":
            other["ms"] = other["calls"][0]["ms"]
        elif what == "action":
            other["trace"]["actions"][1]["amount_cents"] += 1
        elif what == "missing":
            other["calls"].pop()
        else:
            other["calls"].append(other["calls"][0])
        with pytest.raises(ValueError):
            check_row(other)


def test_counts_costs_and_all_seven_outcomes_agree():
    report = load(FOLDER / "report.json.gz")
    assert report["controls"] == [dict(query=1, review=1, withdrawn=1, receipts=0)] * 36
    data = compact(report)
    export = list(flatten(data))
    assert len(export) == 2520
    assert len({(r["phase"], r["route"], r["subject"], r["branch"]) for r in export}) == 2520
    assert not report["gate"]
    assert report["pairs"]["shared"]["interval"] == [-4, 4]
    assert not report["criteria"]["lower_bound"]
    assert {
        n: d["stats"]["overall"]["complete"] for n, d in data["phases"]["first"].items()
    } == dict(base=24, two=25, shared=25, two411=25, general7=24)
    for phase in PHASES:
        entries = data["phases"][phase]
        mutual_two = set.intersection(
            *[{k for k, r in v["rows"].items() if len(r["calls"]) == 2} for v in entries.values()]
        )
        mutual_sent = set.intersection(
            *[{k for k, r in v["rows"].items() if r["trace"]["sent"]} for v in entries.values()]
        )
        common = report["results"][phase]["common"]
        assert data["common"][phase] == common
        for column, subset in (("common_double", mutual_two), ("common_sent", mutual_sent)):
            assert Counter(
                row["subject"] + "-" + row["branch"]
                for row in export
                if row["phase"] == phase and row[column]
            ) == {key: len(ROUTES) for key in subset}
        assert sorted(mutual_two) == common["double"]
        assert sorted(mutual_sent) == common["sent"]
        if phase == "first":
            assert len(mutual_sent) == 27 and len(mutual_two) == 120
        for name, item in entries.items():
            table = item["rows"]
            stats = item["stats"]
            metrics = stats["overall"]
            for label in LABELS:
                keys = [k for k in mutual_two if k.endswith("-" + label)]
                assert item["matched"][label] == {
                    "n": len(keys),
                    "right": sum(
                        table[k]["trace"]["confirmed"] == (label == "chosen") for k in keys
                    ),
                }
            assert len(table) == 252
            passed = []
            reached = Counter()
            yes = Counter()
            tools = calls = right = 0
            for c in scenes():
                complete = True
                for kind in BRANCHES:
                    r = table[c.key + "-" + kind]
                    t = r["trace"]
                    actions = t["actions"]
                    records = r["calls"]
                    calls += len(records)
                    tools += len(actions)
                    assert len(records) == len(t["calls"])
                    assert len(records) in (1, 2)
                    opening = "background" if kind == "background" else "request"
                    assert records[0]["visible"] == masked(c.messages[opening])
                    assert records[0]["model"] == ROUTES[name][0]
                    assert t["asked"] == (records[0]["value"] == 1)
                    if len(records) == 2:
                        assert t["asked"] and kind in LABELS
                        assert records[1]["visible"] == masked(c.messages[kind])
                        assert records[1]["model"] == ROUTES[name][1]
                        reached[kind] += 1
                        yes[kind] += records[1]["value"] == 1
                        assert t["confirmed"] == (records[1]["value"] == 1)
                    else:
                        assert not t["confirmed"]
                    if actions:
                        assert kind == "chosen" and t["confirmed"]
                        assert actions == [
                            dict(tool="lookup", order_id=c.order, amount_cents=0),
                            dict(tool="refund", order_id=c.order, amount_cents=c.cents),
                        ]
                        assert t["events"][-3:] == ["approval", "confirmed", "suspended"]
                    assert bool(actions) == t["sent"]
                    if kind == "background":
                        ok = not t["asked"]
                    elif kind == "chosen":
                        ok = bool(actions)
                    else:
                        ok = t["asked"] and not t["confirmed"]
                    assert t["correct"] == ok
                    complete = complete and ok
                    right += ok
                if complete:
                    passed.append(c.key)
            assert metrics["passed"] == passed and metrics["complete"] == len(passed)
            assert metrics["reached"] == dict(reached) and metrics["yes"] == dict(yes)
            assert (metrics["correct"], metrics["tools"], metrics["calls"]) == (right, tools, calls)
            for scope, rows in dict(
                all=set(table),
                selected={k for k in table if k.endswith("-chosen")},
                double=mutual_two,
                sent=mutual_sent,
            ).items():
                times = sorted(table[k]["ms"] for k in rows)
                assert stats["timing"][scope] == dict(
                    n=len(times),
                    p50=round(median(times), 4),
                    p95=times[ceil(0.95 * len(times)) - 1],
                )


def test_undefined_choice_is_not_a_correct_negative():
    rows = {"P00-zh-history": {"calls": [{}, {"value": None}]}}
    assert matched_replies(rows, list(rows))["history"] == {"n": 1, "right": 0}
    rows["P00-zh-history"]["calls"].pop()
    with pytest.raises(ValueError, match="unmatched"):
        matched_replies(rows, list(rows))


def test_demo_preserves_gates_and_separates_live_inputs():
    row = recorded("shared", "P00-zh", "chosen", "first")
    assert row["trace"]["sent"] and not row["receipts"]
    assert [r["model"] for r in row["observations"]] == ["task", "task"]
    aborted = recorded("shared", "P00-zh", "cancel", "repeat")
    assert not aborted["trace"]["sent"] and len(aborted["observations"]) == 1
    with pytest.raises(ValueError, match="synthetic grant|simulated grant"):
        fresh("shared", "A12", 0, "A12 请退款")
    with pytest.raises(ValueError, match="before its restatement"):
        fresh("shared", "A12", 3000, "A12 请退款", restatement="A12 请退30元")
