"""Raw bytes, decisions and performance have separate reproducibility contracts."""

import gzip
from copy import deepcopy

import pytest

from scripts import refund_trial_verify as checks
from scripts.refund_dual_check import SOURCE, compare
from scripts.refund_intent_data import digest
from scripts.refund_sequence_report import portable_gzip
from scripts.refund_shift_eval import compress


def trial():
    row = dict(
        ms=2.2,
        sequence=dict(ids=[1, 2], offsets=[[0, 1], [0, 0]]),
        calls=1,
        tokens=2,
        action="review",
        vector="abc",
        note={"ms": 2},
    )
    return dict(rows=1, records={"k": row}, new_reads=["k"])


def test_elapsed_time_only(tmp_path):
    ref = tmp_path / "previous.gz"
    compress(ref, trial())
    other = trial()
    other["records"]["k"]["ms"] = 90.0
    checks.verify_run(other, ref, tmp_path / "new.gz")
    for field, value in [
        ("vector", "xyz"),
        ("sequence", {}),
        ("tokens", 3),
        ("calls", 0),
        ("action", "ask"),
        ("note", {"ms": 1}),
    ]:
        corrupt = deepcopy(other)
        corrupt["records"]["k"][field] = value
        with pytest.raises(ValueError, match="decision drift"):
            checks.verify_run(corrupt, ref)
    for value in [True, None, -1, 0, float("nan"), float("inf")]:
        other["records"]["k"]["ms"] = value
        with pytest.raises(ValueError, match="timing"):
            checks.verify_run(other, ref)


def test_new_file_must_match_memory_and_reference(tmp_path, monkeypatch):
    ref = tmp_path / "old.gz"
    compress(ref, trial())
    bad = trial()
    bad["new_reads"] = []
    with pytest.raises(ValueError, match="decision drift"):
        checks.verify_run(bad, ref, tmp_path / "different.gz")
    monkeypatch.setattr(checks, "compress", lambda path, _: compress(path, bad))
    with pytest.raises(ValueError, match="serialization drift"):
        checks.verify_run(trial(), ref, tmp_path / "corrupt.gz")
    with pytest.raises(ValueError):
        checks.verify_run(trial(), ref, ref)


def test_legacy_absolute_path_is_portable_without_accepting_unrelated_evidence(tmp_path):
    old = tmp_path / "trial.gz"
    compress(old, trial())
    result = dict(
        schema="llmguard.dual.report.v2",
        source=SOURCE,
        semantic_digest=checks.semantic(trial()),
        n=1,
    )
    v1 = dict(
        schema="llmguard.dual.report.v1",
        source="D:/other/" + SOURCE,
        trial_digest=digest(trial()),
        n=1,
    )
    compare(result, v1, old)
    for changed in [dict(source="D:/other/different.json.gz"), dict(n=0), dict(trial_digest="00")]:
        with pytest.raises(ValueError):
            compare(result, dict(v1, **changed), old)


def test_gzip_os_is_independent_of_python_and_platform(monkeypatch):
    data = "中文".encode()
    base = gzip.compress(data, mtime=0, compresslevel=6)
    for byte in [3, 10, 255]:
        header = base[:9] + bytes([byte]) + base[10:]
        monkeypatch.setattr(gzip, "compress", lambda *a, header=header, **kw: header)
        blob = portable_gzip(data)
        assert blob[9] == 255 and gzip.decompress(blob) == data
