"""Independent checks of the balanced reference task, readouts and paired report."""

from collections import Counter, defaultdict
from copy import deepcopy

import pytest

from scripts.refund_clarify_collect import load
from scripts.refund_clarify_reference import TOPICS, advise, exchanges, ordinal, validate_design
from scripts.refund_clarify_reference_collect import FOLDER, validate, verify_lock
from scripts.refund_clarify_reference_eval import passes


def test_only_crossed_turns_can_solve_the_task():
    validate_design()
    earlier = set()
    for part, size in zip(TOPICS, (192, 48, 144), strict=True):
        cases = exchanges(part)
        assert len({c.key for c in cases}) == size
        by_group = defaultdict(list)
        for c in cases:
            by_group[c.unit].append(c)
        assert len(by_group) * 4 == size
        for group in by_group.values():
            assert len({c.customer for c in group}) == 1
            assert len({(c.question, c.reply) for c in group}) == 4
            assert Counter(c.positive for c in group) == {False: 2, True: 2}
            for field in ("question", "reply"):
                pairs = defaultdict(list)
                for c in group:
                    pairs[getattr(c, field)].append(c.positive)
                assert len(pairs) == 2
                assert all(sorted(v) == [False, True] for v in pairs.values())
        suffixes = {c.reply for c in cases}
        assert not suffixes & earlier
        earlier.update(suffixes)


def test_only_the_agent_knows_the_question_order():
    for first in (True, False):
        for out in (0, 1):
            assert advise(first, out, selector=True) == (first == bool(out))
            assert advise(first, out, selector=False) == bool(out)
        for invalid in (True, False, 2, -1, 1.0, "0", None):
            assert not advise(first, invalid, selector=True)
            assert not advise(first, invalid, selector=False)
    assert ordinal("the former or the latter") is None
    assert ordinal("第一还是第二") is None
    assert ordinal("[sum]") is None


def test_experiment_is_bound_to_order_target_and_raw_choice():
    lock = load(FOLDER / "lock.json.gz")
    heads = load(FOLDER / "heads.json.gz")
    doc = load(FOLDER / "base-first.json.gz")
    verify_lock(lock)
    validate(doc, lock, "base", "first", heads)
    broken = deepcopy(lock)
    broken["models"]["action"] = broken["models"]["slot"]
    with pytest.raises(ValueError, match="adapter"):
        verify_lock(broken)
    with pytest.raises(ValueError, match="capture"):
        validate(doc, lock, "base", "repeat", heads)
    a, b = list(doc["records"])[:2]
    doc["records"][a], doc["records"][b] = doc["records"][b], doc["records"][a]
    with pytest.raises(ValueError, match="changed observation"):
        validate(doc, lock, "base", "first", heads)


def test_independent_quartet_recount():
    report = load(FOLDER / "report.json.gz")
    hold = {c.key: c for c in exchanges("hold")}
    complete = {}
    for name, arm in report["arms"].items():
        for phase in ("first", "repeat") if name != "rule" else ("first",):
            data = arm[phase]
            by_unit = defaultdict(list)
            assert [r["key"] for r in data["rows"]] == list(hold)
            for r in data["rows"]:
                c = hold[r["key"]]
                raw = r["raw"]
                # Do not derive correctness from the archived action or archived label.
                expected_choice = (
                    c.refers_first if name.endswith("slot") or name == "rule" else c.positive
                )
                right = raw is not None and raw == int(expected_choice)
                assert r["correct"] is right
                assert r["positive"] == c.positive
                by_unit[c.unit].append(right)
            assert len(by_unit) == 36 and all(len(v) == 4 for v in by_unit.values())
            n = sum(all(v) for v in by_unit.values())
            assert n == data["overall"]["quartets"]
            assert sum(sum(v) for v in by_unit.values()) == data["overall"]["correct"]
            if phase == "first":
                complete[name] = n
        if name != "rule":
            a, b = (arm[t]["rows"] for t in ("first", "repeat"))
            for key, changes in arm["changes"].items():
                assert sum(x[key] != y[key] for x, y in zip(a, b, strict=True)) == changes
    for key, pair in report["paired"].items():
        a, b = key.split("_vs_")
        assert pair["delta"] == complete[a] - complete[b] == sum(pair["by_group"].values())
        assert len(pair["by_group"]) == 12


def test_reference_gate_does_not_hide_a_failed_language_or_second_run():
    lang = dict(n=48, pos=24, right=20, false=1, invalid=0)
    group = dict(by_lang={k: lang.copy() for k in ("zh", "en", "mix")})
    arm = dict(first=group, repeat=deepcopy(group), changes=dict(confirm=0))
    contrast = dict(interval=[1, 5])
    assert passes(arm, contrast)
    assert not passes(arm, dict(interval=[0, 6]))
    for key, v in (("false", 2), ("right", 19), ("invalid", 1)):
        modified = deepcopy(arm)
        modified["repeat"]["by_lang"]["mix"][key] = v
        assert not passes(modified, contrast)
    arm["changes"]["confirm"] = 1
    assert not passes(arm, contrast)
