"""Offline acceptance for the repaired research paths. Never fetch or start a model."""

from __future__ import annotations

import argparse
import importlib.util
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
    "clarify_archive",
    "clarify_eval verify",
    "clarify_stress verify",
    "clarify_7b verify",
    "clarify_roles_eval verify",
    "clarify_reply_eval verify",
    "clarify_context verify",
    "clarify_reference_eval verify",
    "clarify_audit",
    "clarify_chain_eval verify",
    "v7_eval verify",
    "v7_context verify",
    "v8_eval verify",
    "v9_eval verify",
    "v9_analysis verify",
    "v10_eval verify",
    "v10_direct verify",
    "v10_cross verify",
    "v10_opening verify",
    "research_regression",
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

# No model weights are required. Each study retains its original comparison
# (including strict digests for V7, V9 and V10).
REFIT = (
    "clarify_eval refit",
    "clarify_roles_eval refit",
    "clarify_reply_eval refit",
    "clarify_context refit",
    "clarify_reference_eval refit",
    "v7_eval refit",
    "v9_eval refit",
    "v10_collect refit",
)


def check(command: str) -> None:
    name, *args = command.split()
    module = "scripts.refund_" + name
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    if command in REFIT:
        # V7 needs its original two-thread reduction order before NumPy loads.
        env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    print("Checking", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=env, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--full",
        action="store_true",
        help="include all 20952 historical two-arm tickets, the new study and diagnostic replays",
    )
    mode.add_argument(
        "--refit",
        action="store_true",
        help="re-fit linear heads from archived features (requires .[research])",
    )
    args = p.parse_args()
    commands: tuple[str, ...] = (*QUICK, *FULL) if args.full else QUICK
    if args.refit:
        if any(importlib.util.find_spec(m) is None for m in ("numpy", "psutil")):
            p.error(
                'head refits require research dependencies: python -m pip install -e ".[research]"'
            )
        commands = REFIT
    for command in commands:
        check(command)
    if args.refit:
        print(f"Verified {len(commands)} head refits from archived features.")
        return
    print(f"Verified {len(commands)} offline checks. See RESULTS.md for failed research criteria.")


if __name__ == "__main__":
    main()
