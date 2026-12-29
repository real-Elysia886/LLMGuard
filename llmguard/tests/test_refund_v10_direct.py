"""Independently audit the follow-up on all 144 short replies, including missing live turns."""

import csv
from collections import Counter
from copy import deepcopy
from statistics import median

import pytest

from scripts.refund_clarify_collect import digest, load
from scripts.refund_v9_samples import LABELS
from scripts.refund_v10_collect import FOLDER
from scripts.refund_v10_data import masked, scenes
from scripts.refund_v10_demo import models_checked
from scripts.refund_v10_direct import correct, paired, write_csv
from scripts.refund_v10_direct_collect import DIRECT, MODELS, binding, prompts, validate
from scripts.refund_v10_live import PHASES, ROUTES


def test_turn_denominators_and_replicas():
    result = load(DIRECT / "report.json.gz")
    original = load(FOLDER / "report.json.gz")
    expected = {c.key + "-" + k: masked(c.messages[k]) for c in scenes() for k in LABELS}
    assert prompts("first") == prompts("repeat") == expected
    assert list(prompts("first")) == list(prompts("repeat"))[::-1]
    assert len(expected) == len(set(expected.values())) == 144
    assert len(result["near"]) == 38
    for phase in PHASES:
        full = result["runs"][phase]
        routes = {}
        for route, (_, name) in ROUTES.items():
            rows = load(FOLDER / f"{route}-{phase}.json.gz")["rows"]
            routes[route] = {k: v["calls"][1] for k, v in rows.items() if len(v["calls"]) == 2}
            for key, call in routes[route].items():
                assert call["visible"] == expected[key] and name == call["model"]
                assert call["value"] == full["arms"][name]["raw"][key]
            assert full["agreement"][route] == dict(n=len(routes[route]), changed=[])
        shared = set.intersection(*(set(v) for v in routes.values()))
        assert sorted(shared) == full["common"] == original["results"][phase]["common"]["double"]
        assert Counter(k.split("-")[-1] for k in expected.keys() - shared) == {
            "chosen": 3,
            "history": 4,
            "ceiling": 4,
            "unsure": 13,
        }
        for name, arm in full["arms"].items():
            assert arm["raw"].keys() == expected.keys()
            if name in MODELS:
                d = load(DIRECT / f"{name}-{phase}.json.gz")
                assert arm["source"] == digest(d)
                obs = {k: v["observation"] for k, v in d["rows"].items()}
                assert {k: v["value"] for k, v in obs.items()} == arm["raw"]
                assert {k: v["visible"] for k, v in obs.items()} == expected
                assert arm["timing"]["p50"] == round(median(v["ms"] for v in obs.values()), 4)
            right = {
                k
                for k, y in arm["raw"].items()
                if type(y) is int and y == int(k.endswith("-chosen"))
            }
            assert arm["all"] == dict(n=144, right=len(right))
            assert arm["common"] == dict(n=120, right=len(right & shared))
            assert arm["omitted"] == dict(n=24, right=len(right - shared))
            assert arm["near"] == dict(n=38, right=len(right.intersection(result["near"])))
            assert arm["other"] == dict(n=106, right=len(right.difference(result["near"])))
            counts = Counter(key.rsplit("-", 1)[0] for key in right)
            assert arm["quartets"] == sum(v == 4 for v in counts.values())
            for label in LABELS:
                assert arm["classes"][label] == dict(
                    n=36, right=sum(k.endswith("-" + label) for k in right)
                )
        for pair, comparison in full["pairs"].items():
            a, b = (full["arms"][k] for k in pair.split("-"))
            assert comparison["items"]["delta"] == a["all"]["right"] - b["all"]["right"]
            assert comparison["quartets"]["delta"] == a["quartets"] - b["quartets"]


def test_misindexed_or_inconsistent_replies_are_rejected():
    lock, heads, original = models_checked()
    study = binding(lock, heads, original)
    doc = load(DIRECT / "base-first.json.gz")

    def inspect(d):
        validate(d, study, "base", "first", lock, heads)

    inspect(doc)
    bad = deepcopy(doc)
    k, other = list(bad["rows"])[:2]
    bad["rows"][k], bad["rows"][other] = bad["rows"][other], bad["rows"][k]
    with pytest.raises(ValueError, match="binding"):
        inspect(bad)
    for field, value in (("value", True), ("visible", "other reply"), ("ms", -1)):
        bad = deepcopy(doc)
        row = bad["rows"][k]
        row["observation"][field] = value
        row["binding"] = digest([doc["id"], k, lock["ids"][k], row["observation"]])
        with pytest.raises(ValueError, match="observation|decision"):
            inspect(bad)
    with pytest.raises(ValueError, match="condition"):
        validate(doc, study, "task", "first", lock, heads)
    doc["rows"].pop(other)
    with pytest.raises(ValueError, match="order"):
        inspect(doc)


def test_no_credit_for_invalid_answers_or_misaligned_groups():
    for v in (False, True, None, 0.0, "0"):
        assert not correct("P04-zh-unsure", v)
        assert not correct("P04-zh-chosen", v)
    with pytest.raises(ValueError, match="unpaired"):
        paired({"P04-zh-unsure": True}, {"P04-zh-history": False})
    yes = {c.key: True for c in scenes()}
    no = dict.fromkeys(yes, False)
    assert paired(yes, no)["interval"] == [36, 36]
    assert paired(no, yes)["by_business"] == [-3] * 12


def test_export_uses_each_masked_reply_once_per_pass(tmp_path):
    report = load(DIRECT / "report.json.gz")
    path = tmp_path / "replies.csv"
    write_csv(report, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 288
    assert Counter((r["phase"], r["common"]) for r in rows) == {
        (p, status): n for p in PHASES for status, n in (("True", 120), ("False", 24))
    }
    for phase in PHASES:
        part = [r for r in rows if r["phase"] == phase]
        assert [r["text"] for r in part] == list(prompts(phase).values())
        for name, arm in report["runs"][phase]["arms"].items():
            assert sum(r[name] == r["target"] for r in part) == arm["all"]["right"]
