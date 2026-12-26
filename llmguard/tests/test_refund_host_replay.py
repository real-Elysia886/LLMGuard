"""Replay all admitted messages. Verify that impossible outcomes cannot enter the report."""

from __future__ import annotations

import copy
import gzip
import json

import pytest

from scripts.refund_agent_dialogues import CASES
from scripts.refund_eval import read
from scripts.refund_host_replay import load, validate, verify
from scripts.refund_inbox_check import RECORD, partitions


@pytest.fixture(scope="module")
def stored():
    return load()


def test_full_replay_rebuilds_and_identifies_every_row(stored):
    data = verify()
    assert data == stored
    keys = set()
    for split, rows, live, _ in partitions():
        for row in rows:
            keys.add(row.key)
            items = data["cases"][row.key]
            want = CASES if live[row.key]["keep"] else ("no_proposal",)
            assert tuple(x["case"] for x in items) == want
            assert all(x["audit"]["consistent"] for x in items)
            committed = {x["case"] for x in items if x["audit"]["receipts"]}
            assert committed == ({"resume", "clarify", "late"} if live[row.key]["keep"] else set())
            if committed:
                assert row.gold
        assert data["summary"][split]["rows"] == len(rows)
    assert keys == set(data["cases"]) and len(keys) == 480
    assert {
        k: sum(g[k] for g in data["summary"].values()) for k in data["summary"]["test"]
    } == dict(
        rows=480,
        proposed=71,
        stopped=409,
        scenarios=1332,
        steps=5788,
        discarded=71,
        simulated_receipts=213,
    )


@pytest.fixture(scope="module")
def example(stored):
    groups = read(RECORD)["groups"]
    for split, rows, _, _ in partitions():
        for row in rows:
            if len(stored["cases"][row.key]) > 1:
                return (
                    row,
                    groups[split]["records"][row.key]["decision"],
                    {i["case"]: i for i in stored["cases"][row.key]},
                )
    raise AssertionError("missing proposed sample")


@pytest.mark.parametrize(
    "change",
    [
        "score",
        "eligible",
        "stale",
        "balance",
        "order",
        "receipt",
        "calls",
        "phase",
        "phase_count",
        "approval",
        "retry",
    ],
)
def test_rejects_bad_trace(example, change):
    row, saved, cases = example
    item = copy.deepcopy(cases["inflight" if change in {"eligible", "stale"} else "resume"])
    steps = item["steps"]
    events = item["audit"]["events"]
    if change == "phase":
        steps[2]["phase"] = "approved_pending_commit"
    elif change == "score":
        steps[1]["result"]["decision"]["student"] += 0.01
    elif change == "eligible":
        steps[2]["result"]["eligible"] = True
    elif change == "stale":
        steps[2]["result"]["stale"] = False
    elif change == "balance":
        steps[3]["balance"] -= row.cents
    elif change == "order":
        item["audit"]["opening"]["order_id"] = "X222"
    elif change == "receipt":
        item["audit"]["receipts"][0]["amount_cents"] += 1
    elif change == "calls":
        item["score_replays"] = 2
    elif change == "phase_count":
        steps[2]["events"] = len(events) + 1
    elif change == "approval":
        events[3]["ticket"] = "other"
    elif change == "retry":
        steps[-1]["receipts"] = 2
    with pytest.raises(ValueError):
        validate(item, row, saved)


def test_report_rejects_missing_cases_without_restarting_models(tmp_path, stored, monkeypatch):
    from scripts import refund_host_replay as module

    monkeypatch.setattr(module, "generate", lambda: stored)
    key = next(iter(stored["cases"]))
    altered = dict(stored, cases={k: v for k, v in stored["cases"].items() if k != key})
    path = tmp_path / "changed.json.gz"
    path.write_bytes(gzip.compress(json.dumps(altered).encode()))
    with pytest.raises(ValueError, match="archive differs"):
        verify(path)
