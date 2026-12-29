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
TYPING = FOLDER / "typing-revisions.json.gz"
# Only these three tracked inputs used CRLF when the historic field runs were
# frozen. Git exports LF. Keep the old lock and reconstruct its exact bytes.
FIELD_CRLF = frozenset({"grounding.py", "planner.py", "replay.py"})


# These files were maintained after the field and product studies. Their
# historical text is inert. Current runs always hash the live checkout.
SCREEN_REVISIONS = FOLDER / "screen-revisions.json.gz"
SCREEN_PATHS = (
    "llmguard/reporters.py",
    "scripts/refund_lineage.py",
    "scripts/refund_spec_eval.py",
)


def prior_sha(path: Path) -> str:
    """Bridge the e079d48 source bytes only for previously frozen studies."""
    if path not in (ROOT / name for name in SCREEN_PATHS):
        return sha(path)
    name = path.relative_to(ROOT).as_posix()
    with gzip.open(SCREEN_REVISIONS, "rt", encoding="utf8") as stream:
        entries = json.load(stream)
    if sorted(entries) != list(SCREEN_PATHS):
        raise ValueError("screen revision inventory drift")
    entry = entries[name]
    return verify_source(name, path, entry, entry["text"])


def typing_revisions() -> dict[str, dict[str, str]]:
    with gzip.open(TYPING, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    if data["schema"] != "llmguard.typing.v1" or not data["modules"]:
        raise ValueError("typing revision inventory drift")
    return data["modules"]


def field_sha(path: Path) -> str:
    """Check the final typed sources before comparing against pre-typing study locks."""
    if path.name in FIELD_CRLF and path.resolve().parent == ROOT / "llmguard":
        raw = path.read_bytes()
        if b"\r" not in raw:
            return hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()
        return hashlib.sha256(raw).hexdigest()
    if path.suffix != ".py" or path.resolve().parent != ROOT / "scripts":
        return prior_sha(path)
    entry = typing_revisions().get(path.name)
    if entry is None:
        return prior_sha(path)
    return verify_source(path.name, path, entry, entry["text"], fingerprint=prior_sha)


def revisions() -> dict[str, dict[str, str]]:
    data = json.loads(LINEAGE.read_text(encoding="utf8"))
    if data["schema"] != "llmguard.source.lineage.v1" or sha(ORIGINAL) != data["archive"]:
        raise ValueError("historical source archive drift")
    return data["modules"]


def verify_source(
    name: str, path: Path, entry: dict[str, str], text: str, *, fingerprint=sha
) -> str:
    old = hashlib.sha256(text.encode("utf8")).hexdigest()
    if old != entry["original"] or fingerprint(path) != entry["maintained"]:
        raise ValueError(f"changed study source or reader: {name}")
    return old


def study_sha(path: Path) -> str:
    """Compute a v1 study reference, retaining strict checks on the running code."""
    if path.suffix != ".py" or path.resolve().parent != ROOT / "scripts":
        return sha(path)
    entry = revisions().get(path.name)
    if not entry:
        return field_sha(path)
    with gzip.open(ORIGINAL, "rt", encoding="utf8") as stream:
        original = json.load(stream)
    return verify_source(path.name, path, entry, original[path.name], fingerprint=field_sha)


def verify() -> None:
    for name in SCREEN_PATHS:
        prior_sha(ROOT / name)
    for name, entry in typing_revisions().items():
        if Path(name).name != name or not name.startswith("refund_") or not name.endswith(".py"):
            raise ValueError("invalid typed source")
        verify_source(name, ROOT / "scripts" / name, entry, entry["text"], fingerprint=prior_sha)
    entries = revisions()
    with gzip.open(ORIGINAL, "rt", encoding="utf8") as stream:
        originals = json.load(stream)
    if set(originals) != set(entries):
        raise ValueError("historical source inventory drift")
    for name, entry in entries.items():
        if Path(name).name != name or not name.startswith("refund_") or not name.endswith(".py"):
            raise ValueError("invalid study source")
        verify_source(name, ROOT / "scripts" / name, entry, originals[name], fingerprint=field_sha)


if __name__ == "__main__":
    verify()
    print("Original sources and maintained readers verified")
