"""Paired analysis, cost, per-language errors and ablations of the locked first run."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_deploy import latency
from scripts.refund_focus_data import EXTERNAL, FAMILIES, GROUPS, group, services
from scripts.refund_focus_eval import ARMS, NEW, PRIOR, archive, path, suite
from scripts.refund_intent_data import digest
from scripts.refund_sequence_replay import changes, stats
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_replay import stub
from scripts.refund_transfer_check import unpack

REPORT = path("fresh", "report")
ABLATIONS = ("sequence", "host_only", "without_joint", PRIOR, NEW)
TERMINAL = ("discard", "stop", "propose")


def decisions(old, new):
    before = new.get("focus", {}).get("prior", stub(new))
    if not old.get("bridge"):
        require(stub(old) == before, "different prior route")
    else:
        require(
            before == dict(action="review", reason="context_guard", calls=0, tokens=0),
            "bridge bypass",
        )
    if old["action"] in TERMINAL or new["action"] in TERMINAL:
        require(stub(new) == stub(old), "terminal decision changed")
    if new["calls"] and old["calls"]:
        require(
            old["vector"] == new["vector"] and old["sequence"] == new["sequence"],
            "different model input or vector",
        )
    note = new.get("focus", {})
    host = ablated = stub(new)
    if "scope" in note and not note["scope"]["hold"]:
        require(new["calls"] == 1 and "position" in new, "missing span")
        host = dict(host, action="ask", reason="host_candidate")
        if "agreement" in note and not note["agreement"]["reason"]:
            ablated = dict(host, reason="without_joint")
    if before["action"] != new["action"]:
        require(
            (
                new["reason"] == "focus_request"
                and before["reason"] == "context_guard"
                and new["action"] == "ask"
                and not before["calls"]
            )
            or (before["reason"] == "supported_defect" and new["action"] == "review"),
            "unexpected focus change",
        )
    return {
        "sequence": before,
        "host_only": host,
        "without_joint": ablated,
        PRIOR: stub(old),
        NEW: stub(new),
    }


def pairs(rows, cases):
    orders: dict[str, dict[str, Case]] = defaultdict(dict)
    for r in rows:
        orders[r.order][group(r)] = r
    require(len(orders) == 80, "service coverage")
    out: dict[str, list[str]] = {}
    for k in ABLATIONS:
        out[k] = []
        for o, part in orders.items():
            require(set(part) == set(GROUPS) - set(EXTERNAL), "incomplete matched set")
            passed = cases[part["standard"].key][k]["action"] == "ask"
            clean = all(
                cases[r.key][k]["action"] not in ("ask", "propose")
                for r in part.values()
                if not r.gold
            )
            if passed and clean:
                out[k].append(o)
    return out


def interval(rows, cases, plan, matched):
    """Resample the 40 services, never the many near-duplicates derived from each."""
    delta: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        if r.gold:
            col = cases[r.key]
            diff = int(col[NEW]["action"] == "ask") - int(col[PRIOR]["action"] == "ask")
            delta[r.group]["all"] += diff
            delta[r.group][r.lang] += diff
            if group(r) == "standard":
                delta[r.group]["matched"] += int(r.order in matched[NEW]) - int(
                    r.order in matched[PRIOR]
                )
    n = len(delta)
    require(n == 40, "bad cluster count")
    rng = random.Random(plan["seed"])
    res: dict[str, list[int]] = {k: [] for k in ("all", "zh", "en", "matched")}
    values = list(delta.values())
    for _ in range(plan["draws"]):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        for k, a in res.items():
            a.append(sum(d[k] for d in draw))
    return {
        k: dict(
            delta=sum(d[k] for d in values),
            low=sorted(a)[249],
            high=sorted(a)[9749],
            wins=sum(d[k] > 0 for d in values),
            losses=sum(d[k] < 0 for d in values),
        )
        for k, a in res.items()
    }


def report(src=None):
    rows, _ = suite("fresh")
    plan, raw = archive("fresh", rows, src)
    live = raw["records"]
    cases = {r.key: decisions(*(live[k + "/" + r.key] for k in ARMS)) for r in rows}
    main = [r for r in rows if group(r) not in EXTERNAL]
    ext = [r for r in rows if group(r) in EXTERNAL]
    matched = pairs(main, cases)

    def score(rows):
        return stats(rows, cases, ABLATIONS)

    def times(k):
        data = [live[k + "/" + r.key] for r in rows]
        return dict(
            all=latency([x["ms"] for x in data]),
            calls=latency([x["ms"] for x in data if x["calls"]]),
            skipped=latency([x["ms"] for x in data if not x["calls"]]),
            max_tokens=max(x["tokens"] for x in data),
        )

    family = {s.order: s.family for s in services()}
    langs = {k: score([r for r in main if r.lang == k]) for k in ("zh", "en")}
    all_stats = score(rows)
    tests = dict(
        bilingual=all(v[NEW]["asked"] > v[PRIOR]["asked"] for v in langs.values()),
        zero_false_questions=all_stats[NEW]["mistakes"] == 0,
        zero_false_proposals=all_stats[NEW]["wrong"] == 0,
        paired=len(matched[NEW]) > len(matched[PRIOR]),
        terminal=all(
            cases[r.key][NEW] == cases[r.key][PRIOR]
            for r in rows
            if cases[r.key][NEW]["action"] in TERMINAL or cases[r.key][PRIOR]["action"] in TERMINAL
        ),
        bounded=all(d["calls"] in (0, 1) and d["tokens"] <= 128 for d in live.values()),
    )
    reach: Counter[str] = Counter()
    for r in rows:
        d = live[NEW + "/" + r.key]
        f = d.get("focus", {})
        if "scope" in f:
            reach["eligible" if not f["scope"]["hold"] else "held"] += 1
            reach["positive_eligible" if not f["scope"]["hold"] else "positive_held"] += int(r.gold)
            reach["joint_veto"] += int(f["veto"] == "unconfirmed_fault")
            reach["accepted"] += int(d["action"] == "ask")
    return dict(
        schema="llmguard.focus.report.v1",
        source=sha(src or path("fresh")),
        interruptions=len(raw["interruptions"]),
        all=all_stats,
        main=score(main),
        external=score(ext),
        languages=langs,
        matched=matched,
        interval=interval(main, cases, plan, matched),
        by_kind={k: score([r for r in rows if group(r) == k]) for k in GROUPS},
        by_family={k: score([r for r in main if family[r.order] == k]) for k in FAMILIES},
        changes=changes(rows, cases, PRIOR, NEW),
        reach=dict(reach),
        gates=tests,
        errors={
            k: [
                r.key
                for r in rows
                if not r.gold and cases[r.key][k]["action"] in ("ask", "propose")
            ]
            for k in ABLATIONS
        },
        latency={k: times(k) for k in ARMS},
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=path("fresh"))
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    result = report(a.trial)
    if a.save:
        compress(a.report, result)
    require(digest(result) == digest(unpack(a.report)), "report drift")
    for k in ("all", "languages", "interval", "reach", "gates", "latency"):
        print(k, result[k])
    print("errors", {k: result["errors"][k] for k in ARMS}, flush=True)
