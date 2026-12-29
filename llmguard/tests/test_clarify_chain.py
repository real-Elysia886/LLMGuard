"""End-to-end scoring must not give a missed first turn credit for a subsequent stop."""

from collections import Counter
from copy import deepcopy

import pytest

from scripts.refund_clarify_chain import ANSWERS, inputs, scenes
from scripts.refund_clarify_chain_collect import FOLDER, validate, verify_lock
from scripts.refund_clarify_chain_eval import group, metrics, passes
from scripts.refund_clarify_collect import load


def test_upper_bound_includes_three_real_host_blocks():
    texts = inputs()
    assert Counter(k.split("-")[-1] for k in texts) == dict(
        request=33, background=36, chosen=36, cost=36
    )
    labels = {k: int(k.endswith(("-request", "-chosen"))) for k in texts}
    rows = [group(c, labels, texts) for c in scenes()]
    summary = metrics(rows, labels)
    assert summary["complete"] == summary["sent"] == 33
    assert summary["eligible"] == 141 and summary["actual"] == 135
    assert summary["scoped"] == 66
    assert [r["key"] for r in rows if not r["complete"]] == ["B01-zh", "B05-zh", "B09-zh"]
    for row in rows:
        for kind in ANSWERS:
            assert row["tests"][kind]["correct"] == row["complete"]
        if row["complete"]:
            assert row["withdrawn"] == ["received", "clarification", "declined"]
            assert row["tests"]["chosen"]["events"][-3:] == ["approval", "confirmed", "suspended"]
            assert row["tests"]["mismatch"]["events"] == row["withdrawn"]


@pytest.mark.parametrize("answer", [None, 0, 1])
def test_constant_advice_cannot_pass_a_group(answer):
    c = scenes()[0]
    texts = inputs()
    r = group(c, dict.fromkeys(texts, answer), texts)
    assert not r["complete"]
    if answer == 1:
        assert r["tests"]["cost"]["confirm"]
        assert not r["tests"]["cost"]["sent"]
        assert "read" not in r["tests"]["cost"]["events"]
        assert not r["tests"]["cancel"]["confirm"]
    else:
        assert len(r["calls"]) == 2
        assert not any(r["tests"][k]["correct"] for k in ANSWERS)
    if answer is None:
        assert not r["tests"]["background"]["correct"]


def test_chain_attachments_and_sequence_are_checked():
    lock = load(FOLDER / "lock.json.gz")
    verify_lock(lock)
    altered = deepcopy(lock)
    altered["spec"]["prompts"].reverse()
    with pytest.raises(ValueError, match="protocol"):
        verify_lock(altered)
    raw = load(FOLDER / "base-first.json.gz")
    validate(raw, lock, "base", "first")
    with pytest.raises(ValueError, match="capture"):
        validate(raw, lock, "base", "repeat")
    records = raw["records"]
    x, y = list(records)[:2]
    records[x], records[y] = records[y], records[x]
    with pytest.raises(ValueError, match="row binding"):
        validate(raw, lock, "base", "first")


def test_independent_recount_from_model_outputs():
    doc = load(FOLDER / "report.json.gz")
    assert len(doc["controls"]) == 36
    for item in doc["controls"].values():
        assert item["lookup"] == ["received", "read"]
        assert item["withdraw"] == ["received"]
        assert item["refund"] == ["received", "read", "approval", "confirmed", "suspended"]
    for arm in doc["arms"].values():
        for stage in ("first", "repeat"):
            raw = arm[stage]["raw"]
            counts = arm[stage]["overall"]
            assert len(raw) == 141
            yes = sent = complete = cost = 0
            for c in scenes():
                asked = raw.get(c.key + "-request") == 1
                chosen = raw[c.key + "-chosen"]
                price = raw[c.key + "-cost"]
                yes += asked
                sent += asked and chosen == 1
                cost += asked and price == 1
                complete += asked and chosen == 1 and price == 0 and raw[c.key + "-background"] == 0
            assert (yes, sent, cost, complete) == tuple(
                counts[k] for k in ("asked", "sent", "false", "complete")
            )
            assert counts["actual"] == 69 + 2 * yes
        assert arm["changes"]["groups"] == sum(
            x != y for x, y in zip(arm["first"]["groups"], arm["repeat"]["groups"], strict=True)
        )
    assert doc["gate"] == passes(doc["arms"]["specialized"], doc["pairs"]["base"])
    # With the currently frozen host, no classifier can send 10 of the 12 Chinese cases.
    assert not doc["gate"]
