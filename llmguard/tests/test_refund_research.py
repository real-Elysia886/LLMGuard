"""Research checkpoints must be verifiable without installing an ML runtime."""

from __future__ import annotations

import math
import shutil
from collections import Counter
from pathlib import Path

import pytest

from scripts.refund_context import confirmed, route
from scripts.refund_corrections import corrections
from scripts.refund_data import rows
from scripts.refund_deploy import FROZEN, RESULT
from scripts.refund_eval import LOCK as PILOT
from scripts.refund_eval import read
from scripts.refund_metrics import calibrate
from scripts.refund_metrics import verify as pilot_verify
from scripts.refund_policy import followup
from scripts.refund_preview import run
from scripts.refund_q8 import predict, vector
from scripts.refund_recheck import check
from scripts.refund_reproduce import commands, differences, resume_fit
from scripts.refund_review import LOCK as REVIEW
from scripts.refund_review import REPORT as SECOND
from scripts.refund_review import screen
from scripts.refund_scenarios import SPLITS, scenarios
from scripts.refund_trial import LOCK, REPORT, replay, validate, verify


@pytest.fixture(scope="module")
def trial():
    return read(FROZEN), read(LOCK), read(REPORT)


def test_pilot_does_not_hide_lexical_false_proposals():
    pilot = pilot_verify(read(Path("evidence/refund-pilot.json")), read(PILOT))
    assert pilot["gate"]["routed_wrong"] == 0
    assert sum(s["end_to_end"]["lora"]["all"]["wrong"] for s in pilot["summary"].values()) == 3
    assert read(SECOND)["gate"]["passes"] is False
    assert read(REVIEW)["runs"]["edited"]["training"]["trainable"] == 81920


def test_all_cpu_predictions_and_thresholds_replay():
    result = verify()
    assert result["gate"]["passes"]
    old = read(RESULT)["summary"]
    assert old["q8"]["all"]["wrong_ids"] == ["SFE005-1"]
    assert old["cautious"]["gate"]["passes"]
    assert old["cautious"]["all"]["correct"] == 41
    assert all(r["all"]["wrong"] == 0 for r in result["regression"].values())
    main = result["results"]
    assert main["ending"]["edge"]["all"]["wrong_ids"] == ["SXEZ001-3"]
    assert [
        main[k]["context"]["all"]["correct"]
        for k in ("q8", "cautious", "student", "ending", "combined")
    ] == [81, 40, 36, 68, 61]
    assert main["combined"]["all"]["calls"] == 108
    assert main["combined"]["context"]["recall_change"]["ci95"] == [0.09375, 0.234375]


def test_screen_rejects_ties_and_does_not_lower_threshold():
    assert calibrate([0.5, 0.5], [True, False]) > 0.5
    with pytest.raises(ValueError):
        calibrate([0, float("nan")], [True, False])
    cal = {
        r.key: dict(distilled=0, lora=int(r.gold)) for r in rows("dev") if r.route()[0] != "host"
    }
    bounds = screen(cal)
    assert bounds["fallback"] and bounds["selected"] == 0 and bounds["student"] > 0


@pytest.mark.parametrize(
    "field,value",
    [("keep", False), ("tokens", 23), ("calls", 0), ("teacher", float("nan")), ("path", "manual")],
)
def test_replay_catches_changed_decision(trial, field, value):
    ref, lock, report = trial
    r = scenarios("context")[1]
    trace = dict(report["live"]["combined"][r.key])
    trace[field] = value
    with pytest.raises(ValueError):
        replay([r], "combined", {r.key: trace}, ref, lock)


def test_changed_screen_is_rejected(trial):
    _, lock, _ = trial
    altered = dict(lock["model"], screen=dict(lock["model"]["screen"], teacher=-1))
    with pytest.raises(ValueError, match="incorrect student"):
        validate(dict(lock, model=altered))


def test_masked_input_single_call_and_no_ledger(trial, tmp_path, monkeypatch):
    ref, lock, _ = trial
    monkeypatch.chdir(tmp_path)
    inputs = []

    def tokenize(text):
        inputs.append(text)
        return [42, 151643]

    calls = []

    def encode(ids):
        calls.append(ids)
        return 0.8

    def decide(message):
        return route(message, "combined", ref, lock["model"], tokenize, encode)

    assert decide("SNZ001 这袋猫粮破了个小口，给我退15元吧。谢谢你们。")["keep"]
    assert inputs == ["[id] 这袋猫粮破了个小口，给我退 [sum] 吧。谢谢你们。"]
    assert (
        decide("SNZ026 雨衣开胶，给我退26元吧，我自己粘。胶水有人送了，退款也免了吧。")["path"]
        == "manual"
    )
    assert decide("SNZ001 请退款。")["keep"] is False
    assert decide("SNZ001 请退我 12 元或 20 元。")["keep"] is False
    assert decide("SNZ001 请退 12 元，SNZ002 请退 20 元。")["keep"] is False
    assert calls == [[42, 151643]]
    assert not list(tmp_path.iterdir())


def test_host_preview_needs_no_files(tmp_path):
    result = run("SNZ001 请退款。", "combined", tmp_path, tmp_path, tmp_path, False)
    assert result["preview_only"] and result["calls"] == 0 and not result["keep"]


def test_isolated_preview_rejects_cross_run_manifests(tmp_path):
    (tmp_path / "evidence").mkdir()
    for path in (FROZEN, LOCK, REPORT):
        shutil.copyfile(path, tmp_path / path)

    def preview():
        return run("SNZ001 请退款。", "combined", tmp_path, tmp_path, tmp_path, True, tmp_path)

    assert preview()["calls"] == 0
    with (tmp_path / LOCK).open("ab") as dst:
        dst.write(b" ")
    with pytest.raises(ValueError, match="mismatched CPU reference"):
        preview()


def test_replication_does_not_mix_fitting_and_scoring(tmp_path):
    def steps(stage):
        return list(commands(stage, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path))

    score = steps("score")
    assert [step[0] for step in score] == [
        "refund_deploy",
        "refund_deploy",
        "refund_context",
        "refund_trial",
        "refund_trial",
        "refund_report",
    ]
    for freeze, evaluate in ((score[0], score[1]), (score[3], score[4])):
        assert (freeze[1], evaluate[1]) == ("freeze", "evaluate")
        assert "--raw-dir" in evaluate
    rebuild = steps("rebuild")
    assert [s[0] for s in rebuild[:2]] == ["refund_gguf", "refund_q8"]
    assert rebuild[2:] == score
    assert [s[0] for s in steps("train")].count("refund_train") == 2
    assert steps("train")[-len(rebuild) :] == rebuild


def test_replication_rejects_partial_results_and_existing_fit(tmp_path):
    with pytest.raises(ValueError, match="incorrect set"):
        check({"comparison.json": {}})
    with pytest.raises(ValueError, match="incomplete replication"):
        differences({"a": {}}, {})
    row = dict(path="q8", keep=True, calls=1, tokens=22, ms=100.0)
    assert not differences({"a": row}, {"a": dict(row, ms=121.2)})
    for key, value in (("path", "manual"), ("keep", False), ("calls", 0), ("tokens", 21)):
        assert differences({"a": row}, {"a": dict(row, **{key: value})}) == ["a"]
    target = tmp_path / "reports/specialize/cpu/fit.json"
    target.parent.mkdir(parents=True)
    target.write_text("preserve", encoding="utf8")
    with pytest.raises(FileExistsError):
        resume_fit(tmp_path)
    assert target.read_text(encoding="utf8") == "preserve"


def test_withdrawals_and_loss_breakdown(trial):
    _, _, record = trial
    batch = [r for split in SPLITS for r in scenarios(split)]
    active = record["live"]["combined"]
    negatives = [r for r in batch if not r.gold]
    assert len(negatives) == 176
    assert not any(active[r.key]["keep"] for r in negatives)
    assert not any(active[r.key]["calls"] for r in negatives if r.key.endswith("-2"))
    assert Counter(
        active[r.key]["path"] for r in batch if r.gold and not active[r.key]["keep"]
    ) == {
        "host": 5,
        "student": 51,
        "manual": 12,
        "q8": 26,
    }
    assert record["regression"]["SFE005-1"]["path"] == "manual"


def test_overflow_skips_without_encoding(trial):
    ref, lock, record = trial
    for r in corrections():
        if r.group.startswith("long-"):
            trace = record["regression"][r.key]
            assert ref["lengths"][r.key] > 128
            assert (
                not trace["keep"] and not trace["calls"] and trace["path"] in ("too_long", "host")
            )
    r = scenarios("context")[1]
    for length in (0, 129):
        result = route(
            r.message,
            "combined",
            ref,
            lock["model"],
            lambda _, n=length: range(n),
            lambda _: pytest.fail("overlong input sent to Q8"),
        )
        assert result["path"] == "too_long" and not result["calls"]
    for n in (1, 128):
        result = route(r.message, "combined", ref, lock["model"], lambda _, n=n: range(n), None)
        assert result["path"] == "needs_review" and not result["keep"]


@pytest.mark.parametrize(
    "text",
    [
        "Refund [sum] for [id]. Scratch that. Thanks.",
        "给我退 [sum]。改主意了。谢谢！",
        "请给我退 [sum]。谢谢？",
        "Refund [sum]. Proceed, actually wait.",
    ],
)
def test_ambiguous_tail_never_uses_thanks_exception(text):
    assert followup(text) and not confirmed(text)


@pytest.mark.parametrize(
    "text", ["Refund [sum] for [id]. Yes, go ahead.", "给我退 [sum]。确认，谢谢。"]
)
def test_full_acknowledgment_allowed_to_reach_teacher(text):
    assert followup(text) and confirmed(text)


def test_q8_requires_exact_length_and_finite_unit_vectors():
    class Fake:
        def __init__(self, v, n):
            self.v, self.n = v, n

        def embed(self, ids):
            return self.v, self.n

    good = [1.0] + [0.0] * 1023
    assert vector(Fake(good, 1), [151643]) == good
    for v, n, ids in [
        (good, 2, [151643]),
        (good, 1, [0]),
        (good[:1], 1, [151643]),
        ([0.0] * 1024, 1, [151643]),
        ([math.nan] + good[1:], 1, [151643]),
        (good, 129, [0] * 128 + [151643]),
    ]:
        with pytest.raises(ValueError):
            vector(Fake(v, n), ids)
    with pytest.raises(ValueError):
        predict(good, dict(w=good, b=float("inf")))
