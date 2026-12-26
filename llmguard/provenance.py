"""Build a small, content-addressed manifest for an experiment directory."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from llmguard.serde import dump, parse, read
from llmguard.verify import verify


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(folder: Path) -> dict[str, Any]:
    """Verify every JSON report and hash every regular file in *folder*.

    The manifest deliberately stores relative names only. It can be copied to a
    different machine without leaking an absolute local path, while still making
    every input to the summary auditable.
    """
    folder = folder.resolve()
    if not folder.is_dir():
        raise ValueError("experiment directory not found")
    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.is_symlink())
    if not files or not any(p.name == "environment.json" for p in files):
        raise ValueError("experiment directory needs environment.json")

    environment = parse(read(folder / "environment.json", 1 * 1024 * 1024))
    if type(environment) is not dict or type(environment.get("model")) is not str:
        raise ValueError("invalid environment manifest")
    reports: list[dict[str, Any]] = []
    for path in files:
        if path.suffix.lower() != ".json" or path.name == "environment.json":
            continue
        report = verify(parse(read(path, 16 * 1024 * 1024)))
        reports.append(
            {
                "file": path.name,
                "schema": report["schema"],
                "metrics": report.get("metrics", report.get("summary", {})),
            }
        )
    if not reports:
        raise ValueError("experiment directory has no verified reports")
    return {
        "schema": "llmguard.evidence.v1",
        "environment": environment,
        "files": [
            {"file": p.name, "sha256": file_sha256(p), "bytes": p.stat().st_size} for p in files
        ],
        "reports": reports,
    }


def manifest_text(folder: Path) -> str:
    """Return canonical JSON suitable for committing or attaching to a CV."""
    return dump(build_manifest(folder))
