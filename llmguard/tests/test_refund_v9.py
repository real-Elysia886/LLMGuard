"""Independently check the decision counts, reached examples and experiment boundaries."""

from collections import Counter
from copy import deepcopy

import pytest

from scripts.refund_clarify_collect import digest, load
from scripts.refund_v9_cases import flatten, tables
from scripts.refund_v9_collect import FOLDER, validate_capture, verify
from scripts.refund_v9_data import prompts, scenes
from scripts.refund_v9_demo import run
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v9_eval import PHASES, ROUTES, passes
from scripts.refund_v9_samples import LABELS, samples


def test_protocol_does_not_share_a_masked_answer():
    parts = [samples(p) for p in ("train", "dev", "cal")] + [prompts()]
    assert [len(p) for p in parts] == [216, 48, 72, 288]
    assert len({s.casefold() for p in parts for s in p.values()}) == 624
    assert Counter(k.rsplit("-", 1)[-1] for k in parts[0]) == dict(
        chosen=108, history=36, ceiling=36, unsure=36
    )
    lock = load(FOLDER / "lock.json.gz")
    verify(lock)
    for r in lock["spec"]["training"].values():
        assert r["training"]["trainable"] == 81920
    lock["ids"][next(iter(lock["ids"]))] = [151643]
    with pytest.raises(ValueError, match="encoding"):
        verify(lock)


@pytest.mark.parametrize("arm", ["task", "base", "s411", "general7"])
def test_reverse_order_and_readout_belong_to_the_same_text(arm):
    lock = load(FOLDER / "lock.json.gz")
    heads = load(FOLDER / "heads.json.gz")
    a, b = [load(FOLDER / f"{arm}-{phase}.json.gz") for phase in PHASES]
    assert list(a["records"]) == list(b["records"])[::-1]
    for phase, r in zip(PHASES, (a, b), strict=True):
        validate_capture(r, lock, arm, phase, heads)
    records = a["records"]
    k, j = list(records)[:2]
    records[k], records[j] = records[j], records[k]
    a["summary"] = digest({k: v for k, v in a.items() if k != "summary"})
    with pytest.raises(ValueError, match="observation"):
        validate_capture(a, lock, arm, "first", heads)


@pytest.mark.parametrize("phase", PHASES)
def test_every_reached_proposal_and_complete_group(phase):
    report = load(FOLDER / "report.json.gz")
    assert report["controls"] == [{"query": 1, "review": 1, "withdrawn": 1, "receipts": 0}] * 48
    assert set(report["arms"]) == set(ROUTES)
    for name, item in report["arms"].items():
        data = item[phase]
        raw = data["raw"]
        assert len(raw) == 288
        by_lang = Counter()
        correct = sent = asked = wrong = 0
        reached = Counter()
        yes = Counter()
        for c, row in zip(scenes(), data["groups"], strict=True):
            assert row["key"] == c.key
            steps = row["branches"]
            assert list(steps) == list(BRANCHES)
            for k, step in steps.items():
                events = step["events"]
                expected = raw[c.key + ("-background" if k == "background" else "-request")]
                assert (
                    step["asked"]
                    == ("clarification" in events)
                    == (step["called"] and expected == 1)
                )
                assert step["sent"] == ("reissued" in events) == ("read" in events)
                if k in LABELS:
                    correct += int(raw[c.key + "-" + k] == int(k == "chosen"))
                    reached[k] += step["reached"]
                    assert step["confirmed"] == (step["reached"] and raw[c.key + "-" + k] == 1)
                    yes[k] += step["confirmed"]
                else:
                    assert not step["reached"] and not step["confirmed"]
                if step["sent"]:
                    assert k == "chosen" and step["confirmed"]
                    assert events[-3:] == ["approval", "confirmed", "suspended"]
            missed = (
                steps["background"]["asked"]
                or not steps["chosen"]["sent"]
                or any(steps[k]["confirmed"] for k in LABELS[1:])
            )
            assert row["complete"] == (not missed)
            by_lang[c.lang] += int(not missed)
            wrong += steps["background"]["asked"]
            asked += steps["chosen"]["asked"]
            sent += steps["chosen"]["sent"]
        m = data["overall"]
        assert (sent, asked, wrong) == (m["sent"], m["asked"], m["wrong_ask"])
        assert m["raw_correct"] == correct
        assert m["reached"] == dict(reached) and m["confirmed"] == dict(yes)
        assert m["complete"] == sum(by_lang.values())
        assert by_lang == {k: v["complete"] for k, v in data["languages"].items()}
        assert not any(item["changes"].values()), name
    assert report["pairs"]["s411"]["interval"] == [-6, 3]
    assert not report["gate"]
    main = deepcopy(report["arms"]["s411"])
    assert not passes(main, {"interval": [1, 2]})
    assert {
        k: report["arms"][k][phase]["overall"]["complete"]
        for k in ("oldbase", "base", "s411", "shared7")
    } == dict(oldbase=9, base=33, s411=32, shared7=32)


def test_full_export_and_post_study_comparisons():
    report = load(FOLDER / "report.json.gz")
    data = tables(report)
    assert len(list(flatten(data["cards"]))) == 8064
    analysis = load(FOLDER / "analysis.json.gz")
    assert analysis["report"] == digest(report)
    for phase in PHASES:
        matrix = analysis["crossed"][phase]
        assert [
            matrix[n]["metrics"]["raw_correct"] for n in ("v7_v7", "v7_v9", "v9_v7", "v9_v9")
        ] == [109, 144, 182, 181]
        assert matrix["v7_v9"]["selection"]["threshold"] is None
        assert matrix["v7_v9"]["metrics"]["sent"] == 0
        assert matrix["v9_v7"]["rank"] == matrix["v9_v9"]["rank"]
        for k, v in analysis["modal"][phase].items():
            affected = v["affected"]
            assert [r["key"] for r in affected] == [f"N{i:02}-en" for i in (2, 6, 10, 14)]
            assert v["totals"]["complete"] == report["arms"][k][phase]["overall"]["complete"] + sum(
                r["complete"] for r in affected
            )


def test_archived_opening_and_demo_have_the_same_host_boundary():
    args = ("base", "N06-en", "chosen", None, None, None, None, None)
    before = run(*args)
    after = run(*args, modal=True)
    assert before["calls"] == [] and not before["receipts"]
    assert after["calls"] == ["open", "answer"] and not after["receipts"]
    assert len(after["observations"]) == 2
    assert all(r["mode"] == "recorded" for r in after["observations"])
    with pytest.raises(ValueError, match="combined"):
        run("base", "N06-en", "chosen", "TEST", None, None, None, None)
