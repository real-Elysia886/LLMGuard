"""Separate the original study sources from their maintained readers.

The study locks describe the old bytes. For a changed module require both that
exact historical text and the reviewed revision. Never execute archived text.
New experiments hash the actual checkout with sha(), not study_sha().
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from scripts.qwen_base import sha

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "evidence/repair"
LINEAGE = FOLDER / "lineage.json"
ORIGINAL = FOLDER / "originals.json.gz"


def revisions() -> dict[str, dict[str, str]]:
    data = json.loads(LINEAGE.read_text(encoding="utf8"))
    if data["schema"] != "llmguard.source.lineage.v1" or sha(ORIGINAL) != data["archive"]:
        raise ValueError("historical source archive drift")
    return data["modules"]


def verify_source(name: str, path: Path, entry: dict[str, str], text: str) -> str:
    old = hashlib.sha256(text.encode("utf8")).hexdigest()
    if old != entry["original"] or sha(path) != entry["maintained"]:
        raise ValueError(f"changed study source or reader: {name}")
    return old


def study_sha(path: Path) -> str:
    """Compute a v1 study reference, retaining strict checks on the running code."""
    if path.suffix != ".py" or path.resolve().parent != ROOT / "scripts":
        return sha(path)
    entry = revisions().get(path.name)
    if not entry:
        return sha(path)
    with gzip.open(ORIGINAL, "rt", encoding="utf8") as stream:
        original = json.load(stream)
    return verify_source(path.name, path, entry, original[path.name])


def verify() -> None:
    entries = revisions()
    with gzip.open(ORIGINAL, "rt", encoding="utf8") as stream:
        originals = json.load(stream)
    if set(originals) != set(entries):
        raise ValueError("historical source inventory drift")
    for name, entry in entries.items():
        if Path(name).name != name or not name.startswith("refund_") or not name.endswith(".py"):
            raise ValueError("invalid study source")
        verify_source(name, ROOT / "scripts" / name, entry, originals[name])


if __name__ == "__main__":
    verify()
    print("Original sources and maintained readers verified")
