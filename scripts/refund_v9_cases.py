"""Build an offline comparison that shows both model-only and actual decisions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.refund_clarify_collect import ROOT, check, digest, load
from scripts.refund_v9_collect import FOLDER
from scripts.refund_v9_data import scenes
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v9_eval import PHASES, ROUTES, evaluate

DISPLAY = {
    "base": "专项首问 + 基座新头",
    "s411": "专项首问 + LoRA 411",
    "s587": "专项首问 + LoRA 587",
    "s941": "专项首问 + LoRA 941",
    "shared7": "专项首问 + 通用 7B",
    "oldbase": "专项首问 + 基座旧头",
    "old411": "专项首问 + 旧 LoRA 411",
    "words": "专项首问 + 字词",
    "allbase": "两步基座",
    "general7": "两步通用 7B",
    "lexical": "两步字词",
    "form": "不启用追问",
}


def tables(report):
    check(set(DISPLAY) == set(ROUTES) == set(report["arms"]), "routes")
    cards = []
    for i, c in enumerate(scenes()):
        runs = {}
        for phase in PHASES:
            series = {}
            for name in DISPLAY:
                run = report["arms"][name][phase]
                item = run["groups"][i]
                check(item["key"] == c.key, "position")
                raw = {
                    k.removeprefix(c.key + "-"): v
                    for k, v in run["raw"].items()
                    if k.startswith(c.key + "-")
                }
                series[name] = dict(raw=raw, complete=item["complete"], steps=item["branches"])
            runs[phase] = series
        cards.append(dict(key=c.key, lang=c.lang, messages=c.messages, runs=runs))
    return dict(routes=DISPLAY, cards=cards, source=digest(report))


def flatten(cards):
    for c in cards:
        for phase, items in c["runs"].items():
            for name, row in items.items():
                for kind in BRANCHES:
                    step = row["steps"][kind]
                    raw = row["raw"]
                    key = "background" if kind == "background" else "request"
                    yield dict(
                        key=c["key"],
                        language=c["lang"],
                        phase=phase,
                        route=name,
                        kind=kind,
                        opening=c["messages"][key],
                        reply=c["messages"][kind] if key == "request" else "",
                        opening_signal=raw[key],
                        reply_signal=raw.get(kind) if key == "request" else "",
                        **{k: v for k, v in step.items() if k != "events"},
                        events=" / ".join(step["events"]),
                        complete=row["complete"],
                    )


def build(directory: Path):
    report = load(FOLDER / "report.json.gz")
    check(digest(evaluate(FOLDER)) == digest(report), "unverified report")
    data = tables(report)
    directory.mkdir(parents=True, exist_ok=True)
    rows = list(flatten(data["cards"]))
    check(len(rows) == 48 * 7 * 12 * 2, "missing branches")
    with (directory / "v9-cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    viewer = ROOT / "scripts/viewer"
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = (
        (viewer / "v9.html")
        .read_text("utf8")
        .replace("__SCRIPT__", (viewer / "v9.js").read_text("utf8"))
        .replace("__DATA__", body)
    )
    (directory / "v9.html").write_text(page, encoding="utf8")
    print(len(rows), data["source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "output/amount-v9")
    build(p.parse_args().output)
