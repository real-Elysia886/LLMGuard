"""Offline acceptance for the repaired research paths. Never fetch or start a model."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Each module owns a check of the archived bytes or a replay against the real host.
QUICK = (
    "lineage",
    "sequence_source --audit",
    "focus_model",
    "dual_check",
    "dual_host",
    "read_check",
    "expanded_host",
    "repair_report --check",
)
FULL = (
    "bridge_eval",
    "bridge_ood evaluate",
    "focus_check",
    "focus_host host",
    "focus_host race",
    "focus_host failures",
    "focus_eval check fresh",
    "focus_eval check held",
    "focus_history",
    "route_review",
    "route_controls",
    "audit_replay",
    "field_eval",
    "reach_probe",
    "separation",
    "perforation",
    "spec_eval",
    "retrospective",
)


def check(command: str) -> None:
    name, *args = command.split()
    module = "scripts.refund_" + name
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    print("Checking", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=env, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full",
        action="store_true",
        help="include all 20952 historical two-arm tickets, the new study and diagnostic replays",
    )
    args = p.parse_args()
    commands = (*QUICK, *FULL) if args.full else QUICK
    for command in commands:
        check(command)
    print(f"Verified {len(commands)} offline checks. See RESULTS.md for failed research criteria.")


if __name__ == "__main__":
    main()
