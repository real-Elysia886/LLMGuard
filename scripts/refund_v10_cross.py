"""Post-study replay of the two independent, single-turn decisions in study ten.

There is no time estimate for a combination we did not measure. Never impute
an answer from an upstream stop, and never send an ineligible turn to a head.
"""

from __future__ import annotations

import argparse
import csv
from functools import cache
from pathlib import Path
from typing import Any

from scripts.qwen_base import sha
from scripts.refund_clarify_collect import ROOT, check, digest, load, save
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v9_samples import LABELS
from scripts.refund_v10_collect import FOLDER
from scripts.refund_v10_data import masked, scenes
from scripts.refund_v10_direct import checked, paired
from scripts.refund_v10_eval import evaluate as live_results
from scripts.refund_v10_live import PHASES, ROUTES, ticket

PLAN = ROOT / "docs/refund-v10-cross-plan.md"
REPORT = ROOT / "evidence/amount-v10-cross/report.json.gz"
OPENINGS = ("task", "base", "general7", "ideal")
REPLIES = ("oldbase", "base", "task", "s411", "s587", "s941", "general7", "words", "stop", "ideal")
PAIRS = (
    ("base", "oldbase"),
    ("s411", "base"),
    ("s587", "base"),
    ("s941", "base"),
    ("task", "general7"),
)
FAILURES = ("background", "missed", "blocked", "rejected", *LABELS[1:])
MEASURES = ("correct", "complete", "sent", "false")


def vote(value):
    check(type(value) is int and value in (0, 1), "invalid decision")
    return value


def record(table, key, value):
    check(table.setdefault(key, vote(value)) == value, "conflicting decisions for " + key)


def observations(cases, live, direct):
    """Require both orders, all repeated openings and every observed second turn to agree."""
    replies: dict[str, dict[str, int]] = {name: {} for name in REPLIES}
    starts: dict[str, dict[str, int]] = {name: {} for name in OPENINGS}
    originals: dict[tuple[str, str], dict[str, Any]] = {}
    texts = {c.key + "-" + k: masked(c.messages[k]) for c in cases for k in LABELS}
    keys = {c.key + "-" + k for c in cases for k in BRANCHES}
    for c in cases:
        for k in ("background", "request"):
            starts["ideal"][c.key + "-" + k] = int(k == "request")
    replies["ideal"] = {k: int(k.endswith("-chosen")) for k in texts}
    for phase in PHASES:
        arms = direct["runs"][phase]["arms"]
        check(set(arms) == set(REPLIES) - {"ideal"}, "reply models")
        for name, arm in arms.items():
            check(arm["raw"].keys() == texts.keys(), "reply coverage")
            for key, v in arm["raw"].items():
                record(replies[name], key, v)
        for route, names in ROUTES.items():
            first, second = names
            doc = load(FOLDER / f"{route}-{phase}.json.gz")
            check(digest(doc) == live["results"][phase]["arms"][route]["source"], "live source")
            check(doc["rows"].keys() == keys, "live coverage")
            traces = originals.setdefault(names, {})
            for key, row in doc["rows"].items():
                calls = row["calls"]
                check(len(calls) in (1, 2), "missing opening")
                group, kind = key.rsplit("-", 1)
                label = "background" if kind == "background" else "request"
                check(calls[0]["model"] == first, "opening model")
                record(starts[first], group + "-" + label, calls[0]["value"])
                if len(calls) == 2:
                    answer = calls[1]
                    check(
                        key in texts
                        and answer["visible"] == texts[key]
                        and answer["model"] == second
                        and vote(answer["value"]) == replies[second][key],
                        "live and direct replies differ",
                    )
                check(
                    digest(traces.setdefault(key, row["trace"])) == digest(row["trace"]),
                    "trace changed",
                )
    check(all(row.keys() == starts["ideal"].keys() for row in starts.values()), "opening coverage")
    return starts, replies, originals


def failure(kind, t):
    if kind == "background":
        result = "background" if t["asked"] else ""
    elif not t["asked"]:
        result = "missed"
    elif kind == "chosen" and not t["sent"]:
        result = "rejected" if kind in t["calls"] else "blocked"
    elif kind in LABELS[1:] and t["confirmed"]:
        result = kind
    else:
        result = ""
    check(t["correct"] is (not result), "incorrect error attribution")
    return result


def replay(cases, starts, replies, originals):
    by_key = {c.key: c for c in cases}

    @cache
    def run(group, kind, first, second):
        def judge(text, field):
            if field in ("background", "request"):
                return first
            check(field == kind and kind in LABELS, "ineligible reply")
            return vote(second)

        return ticket(by_key[group], kind, judge)

    for a in OPENINGS:
        for b in REPLIES:
            original = originals.get((a, b))
            for c in cases:
                for kind in BRANCHES:
                    key = c.key + "-" + kind
                    label = "background" if kind == "background" else "request"
                    first = vote(starts[a][c.key + "-" + label])
                    second = vote(replies[b][key]) if kind in LABELS and first else None
                    t = run(c.key, kind, first, second)
                    if original is not None:
                        check(digest(t) == digest(original[key]), "live trajectory mismatch")
                    yield dict(
                        opening=a,
                        reply=b,
                        subject=c.key,
                        branch=kind,
                        asked=t["asked"],
                        reached=kind in LABELS and kind in t["calls"],
                        suggested=t["confirmed"],
                        sent=t["sent"],
                        correct=t["correct"],
                        failure=failure(kind, t),
                        events=" / ".join(t["events"]),
                    )


def summarize(rows, cases):
    out: dict[str, Any] = {}
    for c in cases:
        items = [r for r in rows if r["subject"] == c.key]
        check([r["branch"] for r in items] == list(BRANCHES), "incomplete branches")
        out[c.key] = dict(
            correct=sum(r["correct"] for r in items),
            complete=all(r["correct"] for r in items),
            sent=sum(r["sent"] for r in items),
            false=sum(r["suggested"] and r["branch"] != "chosen" for r in items),
        )
    stats = {k: sum(r[k] for r in out.values()) for k in MEASURES}
    faults = {k: sum(r["failure"] == k for r in rows) for k in FAILURES}
    reached = {k: sum(r["reached"] and r["branch"] == k for r in rows) for k in LABELS}
    check(len(rows) == 252 == stats["correct"] + sum(faults.values()), "error total")
    check(stats["false"] == sum(faults[k] for k in LABELS[1:]), "suggestions")
    check(
        36 == stats["sent"] + faults["blocked"] + faults["rejected"] + faults["missed"] // 6,
        "lost selections",
    )
    return dict(**stats, reached=reached, failures=faults, groups=out)


def differences(arms):
    def diff(left, right):
        return {k: right[k] - left[k] for k in MEASURES}

    paths = {}
    for order, mid in (
        ("opening_first", arms["general7"]["task"]),
        ("reply_first", arms["task"]["general7"]),
    ):
        paths[order] = [diff(arms["task"]["task"], mid), diff(mid, arms["general7"]["general7"])]
    return paths


def evaluate():
    live = live_results(FOLDER)
    check(digest(live) == digest(load(FOLDER / "report.json.gz")), "live results changed")
    direct = checked()
    cases = scenes()
    starts, replies, originals = observations(cases, live, direct)
    rows = list(replay(cases, starts, replies, originals))
    arms: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for a in OPENINGS:
        arms[a] = {}
        tickets = {}
        groups = {}
        for b in REPLIES:
            items = [r for r in rows if r["opening"] == a and r["reply"] == b]
            stats = summarize(items, cases)
            arms[a][b] = stats
            groups[b] = {key: v["complete"] for key, v in stats["groups"].items()}
            tickets[b] = {r["subject"] + "-" + r["branch"]: r["correct"] for r in items}
            check(stats["reached"] == arms[a][REPLIES[0]]["reached"], "reply changed eligibility")
        comparisons[a] = {
            x + "-" + y: dict(
                complete=paired(groups[x], groups[y]), correct=paired(tickets[x], tickets[y])
            )
            for x, y in PAIRS
        }
    return dict(
        sources=dict(
            plan=sha(PLAN),
            live=digest(live),
            direct=digest(direct),
            implementation=sha(Path(__file__)),
        ),
        matched=len(originals) * len(PHASES) * 252,
        replay=digest(rows),
        arms=arms,
        paths=differences(arms),
        pairs=comparisons,
    ), rows


def export(report, rows, folder):
    folder.mkdir(exist_ok=True, parents=True)
    flat = []
    for a, arms in report["arms"].items():
        for b, stats in arms.items():
            flat.append(
                dict(
                    opening=a,
                    reply=b,
                    **{k: stats[k] for k in MEASURES},
                    **stats["failures"],
                    **{"reached_" + k: v for k, v in stats["reached"].items()},
                )
            )
    for name, data in (("v10-cross.csv", flat), ("v10-cross-cases.csv", rows)):
        with (folder / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("report", "verify", "export"))
    parser.add_argument("--output", type=Path, default=ROOT / "output/amount-v10")
    args = parser.parse_args()
    report, rows = evaluate()
    if args.action == "report":
        save(REPORT, report)
    else:
        check(digest(report) == digest(load(REPORT)), "crossed replay drift")
    if args.action == "export":
        export(report, rows, args.output)
    print("Matched live tickets", report["matched"], "replay rows", len(rows))
    for a, arms in report["arms"].items():
        print(a, {b: [v[k] for k in MEASURES] for b, v in arms.items()})
    print("Post-study replay only", report["paths"], digest(report))


if __name__ == "__main__":
    main()
