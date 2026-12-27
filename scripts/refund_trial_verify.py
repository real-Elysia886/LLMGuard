"""Two distinct checks for an experiment: exact storage and paired decision equality."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import unpack


def semantic(trial: dict[str, Any]) -> str:
    """Only the top-level, positive elapsed time of each observation may vary."""
    rows = trial["records"]
    require(type(rows) is dict and len(rows) == trial["rows"] > 0, "bad trial inventory")
    comparable = {}
    for key, obs in rows.items():
        ms = obs.get("ms") if type(obs) is dict else None
        if not isinstance(ms, (float, int)) or isinstance(ms, bool):
            raise ValueError(f"bad timing {key}")
        require(math.isfinite(ms) and ms > 0, f"bad timing {key}")
        comparable[key] = {k: v for k, v in obs.items() if k != "ms"}
    return digest(dict(trial, records=comparable))


def verify_run(result: dict[str, Any], baseline: Path, destination: Path | None = None) -> None:
    """Never substitute a file readback for the object the producer actually returned."""
    if destination is not None:
        require(destination.resolve() != baseline.resolve(), "refusing to replace reference")
        require(not destination.exists(), "fresh output required")
        compress(destination, result)
        require(digest(unpack(destination)) == digest(result), "serialization drift")
    require(semantic(result) == semantic(unpack(baseline)), "decision drift")
