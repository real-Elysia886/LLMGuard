"""Keep local data out of snapshots and make release checks independent of the host OS."""

import os
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts import bundle


def test_snapshot_uses_the_delivery_list(tmp_path):
    target = tmp_path / "src"
    bundle.snapshot(target)
    data = target / "evidence"
    # Check against upstream, not only against the explicit packaging allow-list.
    # A new study or supporting archive cannot silently disappear in a release.
    for root, pattern in (
        ("evidence", "clarify*/*.json.gz"),
        ("evidence", "amount-v*/*.json.gz"),
        ("docs", "refund-clarify*.md"),
        ("docs", "refund-v*.md"),
    ):
        sources = sorted((bundle.ROOT / root).glob(pattern))
        assert sources
        for path in sources:
            relative = path.relative_to(bundle.ROOT)
            assert (target / relative).read_bytes() == path.read_bytes(), relative
    assert sorted(p.relative_to(data).as_posix() for p in bundle.files(data)) == sorted(
        bundle.EVIDENCE
    )
    assert sorted(p.name for p in (target / "llmguard/assets").iterdir()) == sorted(bundle.ASSETS)
    assert (target / "scripts/bundle.py").is_file()
    assert (target / "llmguard/tests/test_handoff.py").is_file()
    for path in (
        "docs/refund-v10-results.md",
        "docs/refund-v10-direct.md",
        "docs/refund-v10-cross-plan.md",
        "docs/refund-v10-cross.md",
        "docs/refund-v10-opening-plan.md",
        "docs/refund-v10-opening.md",
        "evidence/amount-v10-opening/report.json.gz",
        "scripts/refund_v10_opening.py",
        "evidence/amount-v10-cross/report.json.gz",
        "scripts/refund_v10_cross.py",
        "evidence/amount-v10-direct/report.json.gz",
        "scripts/viewer/v10.html",
        "scripts/viewer/v10.js",
        "evidence/amount-v10/report.json.gz",
        "evidence/amount-v10/head.json.gz",
        "docs/refund-v9-results.md",
        "scripts/viewer/v9.html",
        "scripts/viewer/v9.js",
        "evidence/amount-v9/report.json.gz",
        "evidence/amount-v9/analysis.json.gz",
        "docs/refund-v8-results.md",
        "docs/refund-v7-results.md",
        "scripts/viewer/v7.html",
        "scripts/viewer/v8.html",
        "scripts/viewer/v8.js",
        "evidence/amount-v7/report.json.gz",
        "evidence/amount-v7-context/report.json.gz",
        "evidence/amount-v8/report.json.gz",
        "evidence/repair/screen-revisions.json.gz",
        "docs/refund-clarify-replay.md",
        "docs/refund-next-status.md",
        "scripts/viewer/clarify.html",
        "scripts/viewer/clarify.js",
        "evidence/clarify-context/report.json.gz",
        "evidence/clarify-reference/report.json.gz",
        "evidence/clarify-audit/cases.json.gz",
        "evidence/clarify-chain/report.json.gz",
        "evidence/clarify-7b/report.json.gz",
        "evidence/clarify-roles/report.json.gz",
        "evidence/clarify-reply/report.json.gz",
        "docs/research-summary.md",
        "scripts/refund_clarify_demo.py",
        "evidence/clarify/report.json.gz",
        "evidence/clarify-v2/task-fit.json.gz",
        "evidence/clarify-v2/task-repeat.json.gz",
        "evidence/clarify-v2/report.json.gz",
        "docs/refund-agent.md",
        "scripts/viewer/agent.html",
        "scripts/viewer/intent.js",
        "evidence/refund-agent-repeat.json.gz",
        "evidence/refund-inquiry-model.json",
        "evidence/refund-inbox.json",
        "docs/refund-replay-goal.md",
        "scripts/refund_host_replay.py",
        "evidence/refund-host-replay.json.gz",
        "scripts/viewer/compare.html",
        "scripts/viewer/assist.js",
        "docs/refund-span.md",
        "evidence/compare/v4/replay.json.gz",
        "evidence/span/live.json.gz",
        "evidence/span/host.json.gz",
        "evidence/span/report.json.gz",
        "evidence/contrast/roles.json.gz",
        "evidence/bitext-LICENSE.txt",
        "docs/refund-sequence.md",
        "scripts/viewer/sequence.js",
        "scripts/viewer/sequence.css",
        "scripts/viewer/sequence.html",
        "evidence/components/binding.json",
        "evidence/token/edits.json.gz",
        "evidence/sequence/binding.json",
        "evidence/sequence/live.json.gz",
        "evidence/sequence/host.json.gz",
        "evidence/sequence/race.json.gz",
        "docs/refund-focus-plan.md",
        "evidence/sequence/bridge-ood-model.json",
        "evidence/sequence/bridge-ood-live.json.gz",
        "evidence/sequence/bridge-ood-report.json",
        "evidence/sequence/focus-external.json",
        "evidence/sequence/focus-fresh-live.json.gz",
        "evidence/sequence/focus-fresh-lock.json",
        "evidence/sequence/focus-fresh-report.json.gz",
        "evidence/sequence/focus-held-live.json.gz",
        "evidence/sequence/focus-held-lock.json",
        "evidence/sequence/focus-history.json.gz",
        "evidence/sequence/focus-host.json.gz",
        "evidence/sequence/focus-policy.json",
        "evidence/sequence/focus-race.json.gz",
        "evidence/sequence/focus-services.txt",
        "evidence/sequence/focus.json",
        "docs/refund-focus.md",
        "docs/refund-repair.md",
        "docs/refund-field-plan.md",
        "scripts/viewer/review.html",
        "scripts/viewer/review.css",
        "scripts/viewer/review.js",
        "evidence/repair/past-reads.json.gz",
        "evidence/repair/field-dev.json.gz",
        "evidence/repair/field-hold.json.gz",
        "evidence/repair/expanded-race.json.gz",
        "evidence/repair/typing-revisions.json.gz",
        "evidence/repair/route-controls.json.gz",
        "docs/refund-spec-plan.md",
        "docs/refund-spec.md",
        "scripts/refund_spec.py",
        "scripts/refund_spec_eval.py",
        "scripts/refund_spec_cases.py",
        "scripts/refund_spec_report.py",
        "scripts/refund_showcase.py",
        "scripts/viewer/spec.html",
        "scripts/viewer/interview.html",
        "evidence/spec/PLAN.md",
        "evidence/spec/controls.py.txt",
        "evidence/spec/inputs.json.gz",
        "evidence/spec/observations.json.gz",
        "evidence/spec/retest-lock.json.gz",
        "evidence/spec/retest.json.gz",
    ):
        assert (target / path).is_file()
    assert not any(p.is_dir() for p in (target / "reports", target / "output", target / ".venv"))
    for file in bundle.files(target):
        assert file.suffix not in {".pyc", ".gguf", ".db", ".sqlite", ".log", ".exe"}
    # A manifest cannot detect a forgotten upstream dependency. Execute from the
    # copy without the original tree on PYTHONPATH, then remove a required file.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    code = (
        "from pathlib import Path; from scripts import refund_field_eval as ev; "
        "assert Path(ev.__file__).resolve().parent.parent == Path.cwd(); ev.verified()"
    )
    subprocess.run([sys.executable, "-c", code], env=env, cwd=target, check=True)
    reader = target / "scripts/refund_sequence_fit.py"
    original = reader.read_bytes()
    reader.write_bytes(original + b"\n# unreviewed change\n")
    drift = subprocess.run([sys.executable, "-c", code], env=env, cwd=target, capture_output=True)
    assert drift.returncode != 0 and b"refund_sequence_fit.py" in drift.stderr
    reader.write_bytes(original)
    (data / "sequence/focus-policy.json").unlink()
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=target, capture_output=True)
    assert result.returncode != 0 and b"focus-policy.json" in result.stderr


@pytest.mark.parametrize("entry", ["../note.md", "/tmp/demo", "test/../case", "C:\\temp", "a//b"])
def test_reject_nonportable_inventory_names(entry):
    with pytest.raises(ValueError):
        bundle.delivery_paths([entry])


@pytest.mark.parametrize("change", ["none", "modified", "extra", "missing"])
def test_archive_checks_every_byte_and_name(tmp_path, change):
    folder = tmp_path / "release"
    (folder / "source").mkdir(parents=True)
    (folder / "source/HANDOFF.md").write_bytes(b"test")
    html = folder / "Z.html"
    html.write_bytes(b"example")
    (folder / bundle.MANIFEST).write_text(bundle.manifest(folder), encoding="utf8", newline="\n")
    if change == "modified":
        html.write_bytes(b"updated")
    if change == "extra":
        (folder / "extra.txt").write_bytes(b"extra")
    if change == "missing":
        html.unlink()
    path = tmp_path / "release.zip"
    bundle.archive(folder, path, "release")
    if change == "none":
        assert bundle.verify_archive(path) == 2
    else:
        with pytest.raises(ValueError, match="checksum manifest"):
            bundle.verify_archive(path)


@pytest.mark.parametrize("change", ["none", "missing", "extra", "modified", "second_root"])
def test_standalone_matches_the_full_archive(tmp_path, change):
    full, src = tmp_path / "all.zip", tmp_path / "src.zip"
    with ZipFile(full, "w") as f:
        f.writestr("all/guide.md", b"all")
        f.writestr("all/source/app.py", b"same")
        f.writestr("all/source/data/record.gz", b"data")
    with ZipFile(src, "w") as f:
        f.writestr("src/app.py", b"same" if change != "modified" else b"diff")
        if change != "missing":
            f.writestr("src/data/record.gz", b"data")
        if change in ("extra", "second_root"):
            f.writestr(("src" if change == "extra" else "other") + "/test.py", b"more")
    if change == "none":
        assert bundle.verify_sources(full, src) == 2
    else:
        with pytest.raises(ValueError, match="source"):
            bundle.verify_sources(full, src)


def test_archive_rejects_ambiguous_case(tmp_path):
    path = tmp_path / "archive.zip"
    with ZipFile(path, "w") as z:
        z.writestr("release/FILE", b"a")
        z.writestr("release/file", b"b")
    with pytest.raises(ValueError, match="duplicate path"):
        bundle.verify_archive(path)


def test_build_never_overwrites_a_prior_release(tmp_path):
    old = tmp_path / "release.zip"
    old.write_bytes(b"prior")
    with pytest.raises(FileExistsError, match="fresh output name"):
        bundle.build(tmp_path / "release", None)
    assert old.read_bytes() == b"prior"
