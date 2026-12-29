"""Render offline side-by-side decisions without requiring a model or an HTTP server."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.refund_clarify_collect import ROOT, check, digest, load
from scripts.refund_v8_collect import DEST, PHASES
from scripts.refund_v8_eval import evaluate

NAMES = {
    "s411": "LoRA 411 原阈值",
    "s411_zero": "LoRA 411 零阈值",
    "compact": "0.6B 基座原阈值",
    "compact_zero": "0.6B 基座零阈值",
    "general7": "通用 7B",
    "words": "字词头",
    "s587": "LoRA 587 原阈值",
    "s587_zero": "LoRA 587 零阈值",
    "s941": "LoRA 941 原阈值",
    "s941_zero": "LoRA 941 零阈值",
}


def export(report, rows):
    for phase in PHASES:
        arms = report["runs"][phase]["arms"]
        check(set(arms) == set(NAMES), "routes")
        for arm, r in arms.items():
            for k, row in sorted(rows.items()):
                raw = r["raw"][k]
                trace = report["paths"][k + "." + str(raw)]
                yield dict(
                    key=k,
                    phase=phase,
                    reader=arm,
                    **row,
                    raw=raw,
                    action=r["actual"][k],
                    sent=trace["sent"],
                    events=" / ".join(trace["events"]),
                    score=r["scores"].get(k),
                    threshold=r["threshold"],
                    nearest=report["neighbors"][k][1],
                    similarity=report["neighbors"][k][0],
                )


def build(output):
    report = load(DEST / "report.json.gz")
    check(digest(report) == digest(evaluate(DEST)), "report drift")
    rows = load(DEST / "lock.json.gz")["spec"]["rows"]
    flat = list(export(report, rows))
    check(len(flat) == 2880, "coverage")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "v8-cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    folder = ROOT / "scripts/viewer"
    payload = dict(names=NAMES, rows=rows, runs=report["runs"], neighbors=report["neighbors"])
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    page = (
        (folder / "v8.html")
        .read_text("utf8")
        .replace("__SCRIPT__", (folder / "v8.js").read_text("utf8"))
    )
    (output / "v8.html").write_text(page.replace("__DATA__", text), encoding="utf8", newline="\n")
    print(len(flat), digest(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "output/amount-v8")
    build(p.parse_args().output)
