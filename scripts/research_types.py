"""Run mypy on the research implementation and its delivery tools, including on Windows."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = (
    "components",
    "token",
    "sequence",
    "bridge",
    "focus",
    "dual",
    "field",
    "clarify",
    "v7",
    "v8",
    "v9",
    "v10",
)
MODULES = """
audit_replay exclusive expanded_host form_guard lineage perforation reach_probe
read_check repair_report research_host retrospective route_review route_controls separation
research_regression supervised trial_verify verify spec spec_eval spec_cases spec_report showcase
""".split()


def sources() -> list[str]:
    files = {"scripts/" + name + ".py" for name in ("bundle", "research_types", "review_browser")}
    files.update("scripts/refund_" + name + ".py" for name in MODULES)
    for family in FAMILIES:
        group = sorted((ROOT / "scripts").glob(f"refund_{family}*.py"))
        if not group:
            raise ValueError("missing research family " + family)
        files.update("scripts/" + p.name for p in group)
    return sorted(files)


if __name__ == "__main__":
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--explicit-package-bases",
            "--follow-imports=silent",
            *sources(),
        ],
        cwd=ROOT,
        check=True,
    )
