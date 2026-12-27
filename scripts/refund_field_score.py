"""Fixed paired estimand and branch-specific exposure denominators for study 20."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from scripts.refund_field import counts, outcome
from scripts.refund_shift_eval import require

BRANCHES = ("read", "joint", "joint_eligible", "expanded", "forward", "candidate")
LANGS = ("zh", "en")
LABELS = ("positive", "negative", "unscored")
ARMS = ("dual", "screened")


def summarize(item, prior, now):
    r = item["row"]
    check = now.get("screen", {})
    require(
        (
            now["action"] == prior["action"]
            or (now["action"] == "review" and prior["action"] in ("ask", "propose"))
        )
        and now["calls"] == prior["calls"]
        and now["tokens"] == prior["tokens"]
        and bool(check) == (prior["action"] in ("ask", "propose"))
        and (not check or (check["action"], check["reason"]) == (prior["action"], prior["reason"])),
        "invalid postcondition",
    )
    note = now.get("focus", {})
    reach = dict(
        read=bool(now["calls"]),
        joint="joint" in note,
        joint_eligible="joint" in note and not note["agreement"]["reason"],
        expanded=bool(now.get("dual", {}).get("expanded")),
        forward="peak" in now.get("dual", {}),
        candidate=bool(check),
    )
    return dict(
        group=r["group"],
        lang=r["lang"],
        frame=item["frame"],
        category=item["category"],
        label=item["label"],
        reach=reach,
        dual=outcome(prior),
        screened=outcome(now),
        veto=check.get("hold"),
    )


def correct(r, arm):
    return int(r["label"] == "positive" and r[arm]["written"])


def paired(rows):
    grouped: Counter[str] = Counter()
    for r in rows:
        grouped[r["group"]] += correct(r, "screened") - correct(r, "dual")
    x = list(grouped.values())
    rng = random.Random(200317)
    draws = sorted(sum(rng.choices(x, k=len(x))) / len(x) for _ in range(10000))
    return dict(
        per_business=dict(grouped),
        mean=round(sum(x) / len(x), 4),
        interval=[round(draws[i], 4) for i in (249, 9749)],
    )


def score(results: dict[str, Any]) -> dict[str, Any]:
    rows = list(results.values())
    metrics = {}
    missing = []
    behavior = []
    for lang in (*LANGS, "all"):
        group = [r for r in rows if r["lang"] == lang or lang == "all"]
        parts = {k: counts((r["label"], r[k]) for r in group) for k in ARMS}
        exposure: dict[str, dict[str, dict[str, int]]] = {}
        for branch in BRANCHES:
            exposure[branch] = {}
            for label in LABELS:
                found = [r["group"] for r in group if r["label"] == label and r["reach"][branch]]
                n = len(set(found))
                exposure[branch][label] = dict(rows=len(found), businesses=n)
                if lang != "all" and label != "unscored" and n < 3:
                    missing.append("/".join((lang, branch, label)))
        before = parts["dual"]
        after = parts["screened"]
        if after["mistakes"] or after["wrong_proposals"] or after["unscored_questions"]:
            behavior.append(lang + "/incorrect")
        if not after["correct"] or 5 * after["correct"] < 4 * before["correct"]:
            behavior.append(lang + "/coverage")
        metrics[lang] = dict(**parts, reach=exposure, paired=paired(group))
    return dict(
        metrics=metrics,
        insufficient=missing,
        failed=behavior,
        passes=not (missing or behavior),
        decisions=results,
    )
