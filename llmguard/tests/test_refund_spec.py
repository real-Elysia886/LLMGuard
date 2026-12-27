"""Bound product designs, absent profiles, and full paired observations on the actual host."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_field import encoding, run_ticket
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_shift_data import Case
from scripts.refund_spec import Design, SpecAgent, Specification
from scripts.refund_spec_eval import OBSERVED, REPORT, unpack, verified
from scripts.refund_spec_report import check_docs, collect, render
from scripts.refund_token_replay import callbacks


@pytest.fixture(scope="module")
def experiment():
    return verified(), unpack(REPORT)


def make(suite, profiles, origin=Origin.CUSTOMER):
    inv = suite[0]
    return SpecAgent(
        origin, catalog=inv.catalog(), book=inv.book(), offline=True, specifications=profiles
    )


def test_trial_totals_and_matched_readouts(experiment):
    suite, doc = experiment
    data = collect(suite, doc)
    check_docs(data)
    assert not data["failed"]
    assert len(data["rows"]) == 96
    assert sum(row["trace"]["calls"] for row in data["rows"]) == 80
    assert all(bool(row["trace"]["binding"]) == bool(row["trace"]["calls"]) for row in data["rows"])
    assert data["problems"] == {"ambiguous": 5, "insufficient_fault": 4, "extra_operation": 2}
    for lang, right, wrong, reached, early in (("zh", 49, 9, 9, 11), ("en", 60, 12, 12, 12)):
        m = data["metrics"][lang]
        assert m["before"]["correct"] == m["after"]["correct"] == right
        assert m["before"]["mistakes"] == wrong
        assert m["reached"]["negative"]["businesses"] == reached
        assert m["early"] == early
        assert m["after"]["mistakes"] == m["after"]["proposals"] == 0
        assert m["paired"]["interval"] == [0.0, 0.0]
    old = unpack(OBSERVED)["suites"]
    assert old["catalogue"]["report"]["insufficient"] == []
    assert old["catalogue"]["report"]["metrics"]["all"]["screened"]["mistakes"] == 14
    assert (
        old["explicit"]["report"]["metrics"]["all"]["reach"]["candidate"]["negative"]["rows"] == 0
    )
    page = render(data)
    assert "{{DATA}}" not in page and "PS142-impact" in page
    assert "</script><script>" not in render({"x": "</script><script>"})


@pytest.mark.parametrize(
    "field", ["score", "evidence", "decision", "missing", "pair", "vector", "span"]
)
def test_view_rejects_unpaired_report(experiment, field):
    suite, archived = experiment
    doc = deepcopy(archived)
    key = "PS137-impact"
    if field == "score":
        doc["report"]["metrics"]["all"]["before"]["mistakes"] -= 1
    elif field == "evidence":
        doc["records"][key]["sequence"]["ids"][0] += 1
    elif field == "decision":
        doc["records"][key]["action"] = "ask"
    elif field == "pair":
        doc["records"][key]["position_binding"] = "0" * 64
    elif field == "vector":
        doc["records"][key]["vector"] = doc["records"]["PS142-arrival"]["vector"]
    elif field == "span":
        doc["records"][key]["position"]["evidence"]["hidden"].reverse()
    else:
        del doc["records"][key]
    with pytest.raises(ValueError):
        collect(suite, doc)


def test_profiles_are_exact_and_unique(experiment):
    suite, _ = experiment
    s = suite[1][0]
    for invalid in (None, "", "durable", True):
        with pytest.raises(ValueError):
            Specification(s.listing, s.part, invalid)
    with pytest.raises(ValueError):
        Specification(s.listing, "wrong part", s.design)
    with pytest.raises(ValueError):
        make(suite, [s])
    with pytest.raises(ValueError):
        make(suite, (s, replace(s, design=Design.BREAKAWAY)))
    with pytest.raises(ValueError):
        make(suite, (s, replace(s, listing=replace(s.listing, revision=2))))


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_same_input_different_design_never_authorizes_payment(experiment, lang):
    suite, doc = experiment
    agent = make(suite, suite[1])
    totals = Counter()
    for key, item in suite[2].items():
        r = Case(**item["row"])
        if r.lang != lang or r.group != "PSG01":
            continue
        actual = run_ticket(agent, r, encoding(r, item), record=doc["records"][key])
        assert (actual.get("question") == "intent") == r.gold
        assert (actual["action"] == "ask") == r.gold
        assert actual["action"] != "propose"
        totals["n"] += 1
        totals["asked"] += int(r.gold)
        totals["withheld"] += int(actual["reason"] == "breakaway_design")
    assert totals == {"n": 8, "asked": 5, "withheld": 1}


@pytest.mark.parametrize("diff", ["empty", "other_order", "revision", "title", "component"])
def test_a_missing_or_stale_design_only_demotes(experiment, diff):
    suite, doc = experiment
    key = "PS142-impact"
    item = suite[2][key]
    r = Case(**item["row"])
    s = next(s for s in suite[1] if s.listing.order == r.order)
    changes = {
        "other_order": dict(order="XT005"),
        "revision": dict(revision=2),
        "title": dict(title="新产品"),
        "component": dict(parts=(s.part, "杯垫")),
    }
    profiles = () if diff == "empty" else (replace(s, listing=replace(s.listing, **changes[diff])),)
    actual = run_ticket(make(suite, profiles), r, encoding(r, item), record=doc["records"][key])
    assert (actual["action"], actual["reason"], actual["calls"]) == ("review", "unknown_design", 1)
    assert "question" not in actual


@pytest.mark.parametrize("origin", [Origin.UNKNOWN, Origin.FORWARDED, Origin.STAFF])
def test_an_untrusted_origin_never_uses_a_profile(experiment, origin):
    suite, _ = experiment
    r = Case(**suite[2]["PS142-impact"]["row"])
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        a = make(suite, suite[1], origin)
        d = a.observe(db, "A", r.message, unexpected, unexpected, ask=True)
        assert d == dict(action="review", reason="unverified_channel", calls=0, tokens=0)
        assert db.counts() == (1, 0)


@pytest.mark.parametrize("change", ["withdraw", "restore", "unrelated", "before_form"])
def test_spec_after_change_and_repeat(tmp_path, experiment, change):
    suite, doc = experiment
    key = "PS142-impact"
    rec = doc["records"][key]
    r = Case(**suite[2][key]["row"])
    agent = make(suite, suite[1])
    listing = next(s.listing for s in suite[1] if s.listing.order == r.order)
    tokenize, infer = callbacks(r, rec, rec["tokens"])
    path = tmp_path / "trial.sqlite"
    with CooperativeLedger(path) as db, CooperativeLedger(path) as other:
        setup(db, r, "fresh")

        def during(ids):
            out = infer(ids)
            if change == "withdraw":
                other.receive("A", follow_up=True)
            elif change == "unrelated":
                agent.book.refresh("PS137", ())
            elif change == "restore":
                agent.book.refresh(r.order, ())
                agent.book.refresh(r.order, (listing,))
            return out

        if change == "before_form":
            original = db.ask

            def late(ticket, question):
                other.receive("A", follow_up=True)
                return original(ticket, question)

            db.ask = late
        d = agent.observe(db, "A", r.message, tokenize, during, ask=True)
        assert d["calls"] == 1 and d["tokens"] == rec["tokens"]
        if change == "unrelated":
            assert d["question"] == "intent" and db.counts() == (2, 0)
        else:
            assert d["action"] == "discard" and "question" not in d
            assert db.counts() == (1 if change == "restore" else 2, 0)
        if change != "restore":
            again = agent.observe(other, "A", r.message, unexpected, unexpected, ask=True)
            assert again["action"] == "discard" and again["calls"] == 0
        assert check_audit(other, r)["receipts"] == []
