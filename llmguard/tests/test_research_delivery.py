"""Consistency checks for the supporting reports and versioned study files."""

from __future__ import annotations

import pytest

from llmguard.config import LLMGuardConfig
from llmguard.reporters import JSONReportGenerator
from llmguard.serde import parse
from llmguard.test_suite import TestSuite as Suite
from llmguard.verify import verify
from scripts import bundle, refund_verify


def test_head_refits_are_isolated_and_use_archived_thread_count(monkeypatch):
    import os
    import sys

    calls = []
    monkeypatch.setattr(sys, "argv", ["refund_verify", "--refit"])
    monkeypatch.setattr(refund_verify.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(
        refund_verify.subprocess, "run", lambda cmd, **kwargs: calls.append((cmd, kwargs))
    )
    names = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    for name in names:
        monkeypatch.setenv(name, "6")
    monkeypatch.setenv("PYTHONPATH", "other-checkout")
    refund_verify.main()
    assert len(calls) == 8
    assert {cmd[2] for cmd, _ in calls} == {
        "scripts.refund_" + name
        for name in (
            "clarify_eval",
            "clarify_roles_eval",
            "clarify_reply_eval",
            "clarify_context",
            "clarify_reference_eval",
            "v7_eval",
            "v9_eval",
            "v10_collect",
        )
    }
    for cmd, kwargs in calls:
        assert cmd == [sys.executable, "-m", cmd[2], "refit"]
        assert kwargs["check"] and kwargs["cwd"] == refund_verify.ROOT
        assert all(kwargs["env"][key] == "2" for key in names)
        assert "PYTHONPATH" not in kwargs["env"]
    assert all(os.environ[key] == "6" for key in names)
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["refund_verify", "--full"])
    refund_verify.main()
    assert all("refit" not in cmd and kwargs["env"][names[0]] == "6" for cmd, kwargs in calls)


def test_refit_requires_extra_dependencies_before_start(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["refund_verify", "--refit"])
    monkeypatch.setattr(refund_verify.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(refund_verify, "check", lambda _: pytest.fail("unexpected child"))
    with pytest.raises(SystemExit) as exc:
        refund_verify.main()
    assert exc.value.code == 2 and ".[research]" in capsys.readouterr().err


@pytest.mark.parametrize(
    "field,value",
    [
        ("matched_expected", "invalid"),
        ("matched_expected", 1),
        ("mode", False),
        ("mode", "unknown"),
    ],
)
def test_invalid_detail_field_does_not_round_trip(field, value):
    report = Suite(LLMGuardConfig()).run_suite()
    obj = parse(JSONReportGenerator().generate(report))
    assert verify(obj) == obj
    obj["results"][0]["details"][field] = value
    with pytest.raises(ValueError):
        verify(obj)


def test_delivery_cannot_omit_a_tracked_file_or_admit_a_local_reader(monkeypatch):
    monkeypatch.setattr(
        bundle.subprocess, "check_output", lambda *a, **kw: b"scripts/reader.py\0docs/replay.md\0"
    )
    monkeypatch.setattr(bundle, "source_names", lambda: ["docs/replay.md", "scripts/reader.py"])
    bundle.check_tracked()
    monkeypatch.setattr(bundle, "source_names", lambda: ["scripts/reader.py", "scripts/local.py"])
    with pytest.raises(ValueError, match=r"omitted .*replay.md.*outside index .*local.py"):
        bundle.check_tracked()


@pytest.mark.parametrize(
    "name", ["llmguard/reporters.py", "scripts/refund_lineage.py", "scripts/refund_spec_eval.py"]
)
def test_frozen_readers_reject_a_new_unrecorded_edit(name, tmp_path, monkeypatch):
    from scripts import refund_lineage as lineage
    from scripts.qwen_base import sha

    current = lineage.ROOT / name
    old = lineage.prior_sha(current)
    assert old != sha(current)
    copied = tmp_path / name
    copied.parent.mkdir()
    copied.write_bytes(current.read_bytes())
    monkeypatch.setattr(lineage, "ROOT", tmp_path)
    assert lineage.prior_sha(copied) == old
    copied.write_bytes(current.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="changed study source"):
        lineage.prior_sha(copied)
