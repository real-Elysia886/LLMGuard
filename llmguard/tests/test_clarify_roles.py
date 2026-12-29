"""Exercise accounting, isolation, frozen trial validation and grouped speaker scoring."""

from __future__ import annotations

import copy
from collections import Counter

import pytest

from scripts import refund_clarify_7b as seven
from scripts.refund_clarify_collect import digest, load
from scripts.refund_clarify_data import LANGS
from scripts.refund_clarify_roles import ROLES, split_rows
from scripts.refund_clarify_roles_collect import FOLDER, validate_trial
from scripts.refund_clarify_roles_eval import calibrate, grouped, matched, paired_triples, passes
from scripts.refund_clarify_roles_train import inputs


def test_separate_trial_controls():
    spec = load(seven.DEST / "lock.json.gz")
    first = seven.subset("first", spec)
    assert first[::-1] == seven.subset("repeat", spec)
    assert len(first) == 288
    assert len(seven.subset("speaker", spec)) == 216
    doc = load(seven.DEST / "first.json.gz")
    seven.validate(doc, spec, "first")
    with pytest.raises(ValueError):
        seven.validate(doc, spec, "repeat")
    record = doc["records"][first[0].key]
    record["ms"] += 0.1
    with pytest.raises(ValueError, match="changed observation"):
        seven.validate(doc, spec, "first")


def test_speaker_data_and_no_label_aliases():
    txt, y = inputs()
    assert len(txt) == 576 and y.count(1) == 240
    train, dev, held = [split_rows(s) for s in ("train", "dev", "hold")]
    assert txt == [c.visible() for c in train]
    assert len(dev) == 288 and len(held) == 720
    assert len(set(c.visible().casefold() for c in train + dev + held)) == 1584
    assert len({c.group for c in held}) == 12
    for lang in LANGS:
        sub = [c for c in held if c.lang == lang]
        assert len(sub) == 240 and sum(c.expected == "stop" for c in sub) == 144
        assert Counter(c.key.rsplit("-", 1)[-1] for c in sub) == dict.fromkeys(
            (*ROLES, "plain", "background"), 48
        )
    for c in held:
        assert c.order not in c.visible() and str(c.cents // 100) not in c.visible()


def test_role_match_checks_the_whole_triple_and_ordinary_pair():
    rows = [
        dict(key=c.key, group=c.group, expected=c.expected, actual=c.expected)
        for c in split_rows("hold")
    ]
    assert matched(rows)["all_five"] == 144
    bad = copy.deepcopy(rows)
    bad[1]["actual"] = "intent"
    assert matched(bad)["triples"] == 143 and matched(bad)["ordinary"] == 144
    bad[4]["actual"] = "amount"
    assert matched(bad)["ordinary"] == 143 and matched(bad)["all_five"] == 143
    assert paired_triples(rows, bad)["delta"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        matched(bad[:-1])
    with pytest.raises(ValueError, match="repeated"):
        grouped(rows + [rows[-1]])
    with pytest.raises(ValueError, match="unaligned"):
        paired_triples(rows, rows[::-1])


def test_threshold_excludes_test_and_applies_language_cap():
    dev = split_rows("dev")
    records = {c.key: dict(part="dev", field=c.family) for c in dev}
    scores = [0.6 if c.expected != "stop" else -0.2 for c in dev]
    negatives = [i for i, c in enumerate(dev) if c.lang == "zh" and c.expected == "stop"]
    for i in negatives[:3]:
        scores[i] = 0.4
    winner, grid = calibrate(dev, scores, records)
    assert winner["threshold"] == 0.6
    # 3/168 passes overall, 3/56 fails in one language.
    assert not next(x["feasible"] for x in grid if x["threshold"] == 0.4)
    records[dev[-1].key]["part"] = "hold"
    with pytest.raises(ValueError, match="dev only"):
        calibrate(dev, scores, records)


def test_report_gate_rejects_even_one_tool_error():
    summary = dict(
        overall=dict(
            wrong_tool=0,
            wrong_lookup=0,
            bad_stops=0,
            invalid=0,
            recovered=288,
            right=288,
            negative_turns=1152,
        ),
        matched=dict(triples=144, n=144, ordinary=144),
        by_lang={k: dict(right=96, pos=96, false=0, neg=144) for k in LANGS},
    )
    assert passes(summary, summary, dict(interval=[1, 3]))
    assert not passes(summary, summary, dict(interval=[0, 3]))
    for k in ("wrong_tool", "wrong_lookup", "bad_stops", "invalid"):
        bad = copy.deepcopy(summary)
        bad["overall"][k] = 1
        assert not passes(bad, summary, dict(interval=[1, 3]))


def test_role_archive_rejects_substitution_and_head_drift():
    required = (
        FOLDER / "lock.json.gz",
        FOLDER / "heads.json.gz",
        FOLDER / "role-hold.json.gz",
    )
    assert all(path.is_file() for path in required)
    lock = load(FOLDER / "lock.json.gz")
    heads = load(FOLDER / "heads.json.gz")
    archive = load(FOLDER / "role-hold.json.gz")
    validate_trial(archive, lock, "hold", "role", heads)
    bad = copy.deepcopy(heads)
    bad["arms"]["role"]["selected"]["threshold"] = 0.4321
    with pytest.raises(ValueError, match="wrong trial"):
        validate_trial(archive, lock, "hold", "role", bad)
    k1, k2, *_ = archive["records"]
    rows = archive["records"]
    rows[k1], rows[k2] = rows[k2], rows[k1]
    with pytest.raises(ValueError, match="invalid row"):
        validate_trial(archive, lock, "hold", "role", heads)


def test_changes_are_counted_per_key_not_per_score():
    doc = load(seven.DEST / "report.json.gz")
    for k in ("actual", "choice", "events"):
        items = [{r["key"]: r[k] for r in doc[s]["rows"]} for s in ("first", "repeat")]
        assert items[0].keys() == items[1].keys()
        assert sum(v != items[1][key] for key, v in items[0].items()) == doc["changes"][k]
    assert doc["first"]["source"] == digest(load(seven.DEST / "first.json.gz"))
