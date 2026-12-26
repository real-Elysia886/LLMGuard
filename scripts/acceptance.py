"""One offline release check. Run in the source root or against an installed wheel."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from llmguard import __version__
from llmguard.benchmark import benchmark
from llmguard.budget import from_verified
from llmguard.compare import compare
from llmguard.drill import run_drill
from llmguard.impact import impact
from llmguard.replay import evaluate, load_scenarios
from llmguard.samples import samples
from llmguard.serde import dump, write
from llmguard.triage import BGE_ID
from llmguard.verify import verify


def require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError("acceptance failed: " + label)


def transaction(root: Path) -> dict:
    """Use separate CLI processes for receipt, clarification, review and recovery."""
    db = str(root / "synthetic.db")

    def command(*args):
        output = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "llmguard", *args, "--db", db],
            check=True,
            stdout=subprocess.PIPE,
        )
        return json.loads(output.stdout)

    def ledger(action, *args):
        return command("ledger", "--order", "R601", "--action", action, *args)

    ledger("register", "--ticket", "MAIN", "--paid-cents", "10000", "--authorized-cents", "6000")
    first = command(
        "agent", "--planner", "student", "--ticket", "MAIN", "--request", "R601 请退款。"
    )
    require(first["execution"]["status"] == "clarification", "missing amount")
    ledger(
        "reissue",
        "--ticket",
        "MAIN",
        "--next-ticket",
        "REPLY",
        "--revision",
        "0",
        "--authorized-cents",
        "1200",
    )
    reply = command(
        "agent", "--planner", "student", "--ticket", "REPLY", "--request", "R601 请退我 12 元。"
    )
    require(reply["execution"]["status"] == "approval", "review required")
    ledger("approve", "--ticket", "REPLY", "--revision", "0")
    for expected in ["approved", "already_committed"]:
        outcome = command("agent", "--ticket", "REPLY", "--resume")
        require(outcome["execution"]["status"] == expected, expected)
    audit = verify(ledger("audit"))
    require(
        len(audit["receipts"]) == 1 and audit["remaining_cents"] == 8800,
        "duplicate or wrong balance",
    )
    return audit


def check(stress: bool) -> dict:
    replay = verify(evaluate(load_scenarios()))
    require(replay["metrics"]["mismatches"] == 0, "policy replay")
    runs = samples()
    paired = {r["mode"]: r for r in runs if r.get("split") == "unseen"}
    student, linear, hybrid = (paired["intent-" + name] for name in ("student", "linear", "hybrid"))
    curve = from_verified(student, linear, hybrid)["points"]
    for index, right, calls in [(0, 136, 0), (9, 141, 45), (-1, 133, 88)]:
        point = curve[index]
        require(
            (point["correct"], point["calls"], point["wrong"]) == (right, calls, 0),
            "frozen comparison",
        )
    pair = compare(student, hybrid)["changes"]
    limits = {}
    for name in ("intent-pass", "intent-hybrid"):
        (p,) = [q for q in impact(paired[name])["policies"] if q["limit"] == 5000]
        limits[name] = {k: v for k, v in p.items() if k != "outcomes"}
    require(
        limits["intent-pass"]["wrong_cents"] == 80783
        and limits["intent-hybrid"]["wrong_commits"] == 0,
        "impact",
    )
    bank = benchmark()
    (bge,) = [r for r in bank["runs"] if r["method"] == BGE_ID and r["shots"] == 0]
    require(bge["metrics"]["top1"] == 2706, "public benchmark")
    with TemporaryDirectory() as temp:
        audit = transaction(Path(temp))
    drill = verify(run_drill(16, 50) if stress else run_drill(4, 3))
    race = drill["race"]
    return dict(
        version=__version__,
        python=sys.version.split()[0],
        runs=len(runs),
        replay=replay["metrics"],
        budget=curve[9],
        paired=pair,
        simulation=limits,
        banking77=bge["metrics"],
        recoveries=len(drill["crashes"]),
        submissions=race["rounds"] * race["workers"],
        duplicates=race["duplicates"],
        receipts=len(race["audit"]["receipts"]),
        audit=audit,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stress", action="store_true", help="use 16 workers and 50 rounds instead of 4 and 3"
    )
    p.add_argument(
        "-o", "--output", type=Path, help="optional new directory for acceptance summary and audit"
    )
    cfg = p.parse_args()
    if cfg.output and cfg.output.exists():
        p.error("choose a new directory")
    report = check(cfg.stress)
    audit = report.pop("audit")
    if cfg.output:
        cfg.output.mkdir(parents=True)
        write(cfg.output / "acceptance.json", dump(report))
        write(cfg.output / "audit.json", dump(audit))
    print(
        "OK",
        report["version"],
        "|",
        report["runs"],
        "bundled runs |",
        report["budget"]["correct"],
        "/ 180 correct |",
        report["budget"]["calls"],
        "calls |",
        report["submissions"],
        "submissions |",
        report["receipts"],
        "receipt |",
        report["duplicates"],
        "duplicates |",
        report["recoveries"],
        "recoveries",
    )
