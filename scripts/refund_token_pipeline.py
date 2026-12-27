"""Exclusive collector for the four training sets and audit of the overlapping context read."""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

from llmguard.serde import parse
from scripts import refund_token_edits as extra
from scripts.qwen_base import sha
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_collect import FOLDER, SOURCES, job, manifest, material, settings
from scripts.refund_transfer_check import unpack

INCIDENT = FOLDER / "concurrent.json.gz"


@contextmanager
def exclusive(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "token-pipeline.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("collector already running") from e
        yield


def recover(path, clean, incident=INCIDENT):
    """Recover only the original, complete run. No merging, reordering or missing rows."""
    rows, old = material("context")
    stamp = digest(manifest("context", rows, old, None))
    keys = [x.row.key for x in rows]
    raw = sha(path)
    first = {}
    second = []
    with path.open("rb") as f:
        for i, line in enumerate(f):
            obj = parse(line.decode("utf8"))
            require(obj["plan"] == stamp and obj["run"] in ("1", "2"), "unrelated job")
            k = obj["key"]
            if obj["run"] == "1":
                require(k == keys[len(first)] and "record" in obj, "incomplete main read")
                first[k] = line
            else:
                second.append([i, obj])
    require(len(first) == len(keys) and sha(path) == raw, "not finished")
    validate_duplicates(
        second, {k: parse(line.decode("utf8"))["record"] for k, line in first.items()}
    )
    require(not clean.exists() and not incident.exists(), "fresh recovery targets required")
    clean.parent.mkdir(parents=True, exist_ok=True)
    with clean.open("xb") as f:
        f.writelines(first.values())
    compress(incident, dict(raw=raw, main=sha(clean), excluded=second))


def validate_duplicates(second, records):
    require(
        len(second) == 123 and second[-1][1].get("interrupted") == "ConnectionError",
        "unexpected event",
    )
    keys = list(records)
    start = keys.index(second[0][1]["key"])
    previous = -1
    for j, (n, obj) in enumerate(second):
        k = obj["key"]
        require(n > previous and k == keys[start + j] and obj["run"] == "2", "unrelated key")
        previous = n
        if j < len(second) - 1:
            before = records[k]
            observed = obj["record"]
            require(
                set(before) == set(observed)
                and all(
                    digest(v) == digest(before[key]) for key, v in observed.items() if key != "ms"
                ),
                "different duplicate observation",
            )


def audit(incident=INCIDENT):
    report = unpack(incident)
    doc = unpack(FOLDER / "context.json.gz", 160 * 1024**2)
    validate_duplicates(report["excluded"], doc["records"])
    require(
        all(row["plan"] == digest(doc["meta"]) for _, row in report["excluded"]), "unexpected plan"
    )
    return len(report["excluded"]) - 1


def collect(a):
    with exclusive(a.journals):
        if a.recover:
            require(a.source == "context" and a.collect, "context collection required")
            recover(a.recover, a.journals / "tokens-context.jsonl", a.folder / INCIDENT.name)
        for k in [a.source] if a.source else (*SOURCES, "edits"):
            if k == "edits":
                job(a, k, extra.checked(), source=Path(extra.__file__))
            else:
                job(a, k, *material(k))
    if a.folder == FOLDER and INCIDENT.exists() and a.source in (None, "context"):
        print("excluded duplicate reads", audit())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--source", choices=(*SOURCES, "edits"))
    p.add_argument("--recover", type=Path)
    collect(p.parse_args())
