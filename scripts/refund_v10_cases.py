"""Build a self-contained, model-free review page and one row per measured conversation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.refund_clarify_collect import ROOT, check, digest, load
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v9_samples import LABELS
from scripts.refund_v10_collect import FOLDER
from scripts.refund_v10_data import scenes
from scripts.refund_v10_direct import checked, write_csv
from scripts.refund_v10_eval import evaluate
from scripts.refund_v10_live import PHASES, ROUTES

TITLES = {
    "shared": "0.6B 专项共享",
    "two": "专项 + 基座",
    "base": "0.6B 基座共享",
    "two411": "专项 + LoRA 411",
    "general7": "通用 7B",
}


def matched_replies(rows, common):
    """Post-study diagnostic on the *same* second turns, independent of the host outcome."""
    counts = {k: dict(n=0, right=0) for k in LABELS}
    for key in common:
        kind = key.rsplit("-", 1)[1]
        calls = rows[key]["calls"]
        check(kind in counts and len(calls) == 2, "unmatched second turn")
        choice = calls[1]["value"]
        counts[kind]["n"] += 1
        counts[kind]["right"] += type(choice) is int and choice == int(kind == "chosen")
    return counts


def compact(report, folder=FOLDER):
    check(set(TITLES) == set(ROUTES), "deployment names")
    runs: dict[str, dict[str, dict[str, object]]] = {}
    for phase in PHASES:
        runs[phase] = {}
        for route in TITLES:
            doc = load(folder / f"{route}-{phase}.json.gz")
            arm = report["results"][phase]["arms"][route]
            check(digest(doc) == arm["source"], "unverified run")
            rows = {}
            for k, r in doc["rows"].items():
                calls = [{a: v[a] for a in ("visible", "ms", "model", "value")} for v in r["calls"]]
                rows[k] = dict(ms=r["ms"], trace=r["trace"], calls=calls)
            common = report["results"][phase]["common"]
            runs[phase][route] = dict(
                rows=rows, stats=arm, matched=matched_replies(rows, common["double"])
            )
    return dict(
        titles=TITLES,
        phases=runs,
        branches=BRANCHES,
        source=digest(report),
        subjects={c.key: c.messages for c in scenes()},
        gate=report["gate"],
        pair=report["pairs"]["shared"],
        changes=report["changes"],
        common={p: report["results"][p]["common"] for p in PHASES},
    )


def flatten(data):
    for phase, runs in data["phases"].items():
        for route, run in runs.items():
            for k, r in run["rows"].items():
                subject, kind = k.rsplit("-", 1)
                msg = data["subjects"][subject]
                t = r["trace"]
                row = dict(
                    phase=phase,
                    route=route,
                    subject=subject,
                    branch=kind,
                    initial=msg["background" if kind == "background" else "request"],
                    scripted_reply="" if kind == "background" else msg[kind],
                    delivered_reply=t["asked"] and kind != "background",
                    confirmation=msg["refund"] if t["sent"] else "",
                    asked=t["asked"],
                    suggested=t["confirmed"],
                    sent=t["sent"],
                    reason=t["reason"],
                    correct=t["correct"],
                    complete=subject in run["stats"]["overall"]["passed"],
                    milliseconds=r["ms"],
                    calls=len(r["calls"]),
                    common_double=k in data["common"][phase]["double"],
                    common_sent=k in data["common"][phase]["sent"],
                    events=" / ".join(t["events"]),
                    actions=json.dumps(t["actions"], ensure_ascii=False),
                )
                for i in (0, 1):
                    call = r["calls"][i] if len(r["calls"]) > i else {}
                    for field in ("model", "visible", "value", "ms"):
                        row[f"call{i + 1}_{field}"] = call.get(field, "")
                yield row


def build(directory: Path):
    report = load(FOLDER / "report.json.gz")
    check(digest(report) == digest(evaluate(FOLDER)), "replay first")
    data = compact(report)
    direct = checked()
    data["direct"] = dict(
        source=digest(direct),
        near=direct["near"],
        readings={
            phase: {name: arm["raw"] for name, arm in run["arms"].items()}
            for phase, run in direct["runs"].items()
        },
    )
    write_csv(direct, directory / "v10-direct.csv")
    rows = list(flatten(data))
    check(len(rows) == 2520, "missing observations")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "v10-cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    assets = ROOT / "scripts/viewer"
    js = (assets / "v10.js").read_text("utf8")
    source = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    page = (
        (assets / "v10.html")
        .read_text("utf8")
        .replace("__SCRIPT__", js)
        .replace("__DATA__", source)
    )
    (directory / "v10.html").write_text(page, encoding="utf8")
    print(len(rows), data["source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "output/amount-v10")
    build(p.parse_args().output)
