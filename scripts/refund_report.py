"""Build a single-file offline viewer from verified CPU traces, with no local weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_context import MODES
from scripts.refund_data import ROOT
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_scenarios import SPLITS, scenarios
from scripts.refund_trial import LOCK, REPORT, verify

ASSETS = ROOT / "scripts" / "viewer"
DEFAULT = Path("output/LLMGuard-Q8.html")


def data():
    report = verify()
    results = report["results"]
    record = read(REPORT)
    cuts = [read(FROZEN)["screen"], read(LOCK)["model"]["screen"]]
    summaries = {}
    samples = []
    for split in SPLITS:
        summaries[split] = {mode: results[mode][split]["all"] for mode in MODES}
        for r in scenarios(split):
            traces = {mode: record["live"][mode][r.key] for mode in MODES}
            samples.append(
                dict(
                    split=split,
                    key=r.key,
                    order=r.order,
                    lang=r.lang,
                    message=r.message,
                    masked=r.text,
                    gold=r.gold,
                    trace=traces,
                )
            )
    return dict(
        rows=samples,
        totals=summaries,
        modes=MODES,
        thresholds=cuts,
        ci=results["combined"]["context"]["recall_change"],
        digest=sha(REPORT),
        ready=record["runtime"]["ready_ms"],
        memory=record["runtime"]["server_peak_mib"],
    )


def build(path):
    obj = data()
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    html = (ASSETS / "lab.html").read_text(encoding="utf-8")
    for placeholder, source in (("/*CSS*/", "lab.css"), ("/*JS*/", "lab.js")):
        html = html.replace(placeholder, (ASSETS / source).read_text(encoding="utf-8"))
    html = html.replace("/*DATA*/", payload)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print(path.resolve(), path.stat().st_size, "bytes", len(obj["rows"]), "samples")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=DEFAULT)
    build(p.parse_args().output)
