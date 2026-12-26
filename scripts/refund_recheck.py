"""Replay a second CPU build against the first run without any model, server or GPU."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.refund_data import ROOT
from scripts.refund_deploy import FROZEN, RESULT
from scripts.refund_eval import read, write
from scripts.refund_reproduce import CONTEXT, LOCK, REPORT, TRIAL, comparison

ARCHIVE = Path("evidence/refund-rebuild.json.gz")
FILES = (FROZEN, RESULT, CONTEXT, TRIAL, Path("comparison.json"))


def collect(folder, archive):
    # Include only measurements. Both runs must refer to the same original BF16 evidence.
    for path in (LOCK, REPORT):
        if (ROOT / path).read_bytes() != (folder / path).read_bytes():
            raise ValueError("changed BF16 evidence")
    records = {path.name: read(folder / path) for path in FILES}
    check(records)
    with archive.open("xb") as dst:
        payload = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
        dst.write(gzip.compress(payload, mtime=0))


def check(records):
    if set(records) != {p.name for p in FILES}:
        raise ValueError("incorrect set of CPU artifacts")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "evidence").mkdir()
        for path in FILES:
            write(folder / path, records[path.name])
        for path in (LOCK, REPORT):
            shutil.copyfile(ROOT / path, folder / path)
        # The verifier also recomputes both deployment arms and validates the lock chain.
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, "-m", "scripts.refund_trial", "verify"],
            cwd=folder,
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        result = comparison(folder, "rebuild")
        if result != records["comparison.json"]:
            raise ValueError("replication comparison changed")
        if (
            not all(result[k] for k in ("same_gguf", "same_cutoffs", "same_student"))
            or any(result["changed"].values())
            or not result["gate"]["passes"]
        ):
            raise ValueError("replication differs from the archived result")
        return result


def verify(archive=ARCHIVE):
    return check(json.loads(gzip.decompress(archive.read_bytes())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path, help="directory produced by --stage rebuild")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.archive)
    print("Verified replication", verify(args.archive))
