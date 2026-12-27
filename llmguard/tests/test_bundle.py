"""Keep local data out of snapshots and make release checks independent of the host OS."""

from zipfile import ZipFile

import pytest

from scripts import bundle


def test_snapshot_uses_the_delivery_list(tmp_path):
    target = tmp_path / "src"
    bundle.snapshot(target)
    data = target / "evidence"
    assert sorted(p.relative_to(data).as_posix() for p in bundle.files(data)) == sorted(
        bundle.EVIDENCE
    )
    assert sorted(p.name for p in (target / "llmguard/assets").iterdir()) == sorted(bundle.ASSETS)
    assert (target / "scripts/bundle.py").is_file()
    assert (target / "llmguard/tests/test_handoff.py").is_file()
    for path in (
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
    ):
        assert (target / path).is_file()
    assert not any(p.is_dir() for p in (target / "reports", target / "output", target / ".venv"))
    for file in bundle.files(target):
        assert file.suffix not in {".pyc", ".gguf", ".db", ".sqlite", ".log", ".exe"}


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
