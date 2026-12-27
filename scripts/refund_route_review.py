"""Recount exposures and opportunity costs from individual frozen actions, independently of prose."""

from __future__ import annotations

from collections import Counter
from typing import Any

from scripts import refund_focus_policy as fp
from scripts import refund_sequence_agreement as ag
from scripts.refund_dual_check import REPORT as DUAL_REPORT
from scripts.refund_focus import event_guard
from scripts.refund_focus_check import REPORT
from scripts.refund_focus_data import EXTERNAL, FAMILIES, cases, group, services
from scripts.refund_focus_eval import MAXIMUM, path
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack

LABELS = dict(zip(FAMILIES, ("无障碍", "运动", "展示", "餐饮", "活动"), strict=True))


def controls():
    """Reconstruct which partial development controls survive the remaining predicate checks."""
    prior = fp.read(fp.NET)["development"]
    signals = fp.features_for_pair()
    table = fp.lookup()
    rule = ag.Agreement()
    results = {}
    for _, items, *_ in fp.groups():
        for ex in items:
            r = ex.row
            if ex.split != "dev" or r.gold:
                continue
            p = prior[r.key]["predictions"]["bidirectional"]
            prefix = (ex.subject if r.lang == "zh" else "the " + ex.subject + " ") + ex.tail
            if (
                fp.inspect_tail(prefix, ex.tail, r.lang, table) not in fp.PERMITTED
                or p["score"] < fp.MINIMUM
                or max(p["tags"]) >= fp.CEILING
            ):
                continue
            sig = signals[r.key]
            reason = (
                event_guard(ex.tail, r.lang)
                or ag.contract(ex.tail)
                or ("independent_intrusion" if max(sig["outlier"]) >= ag.PEAK else None)
                or ag.decision(
                    p["score"],
                    max(p["tags"]),
                    ag.witness(sig["scores"]),
                    rule.cuts["bidirectional"][r.lang],
                )
            )
            results[r.key] = dict(lang=r.lang, reason=reason)
    return results


def decision(d):
    return {key: d[key] for key in ("action", "reason", "calls", "tokens")}


def review():
    bank = cases()
    report = unpack(REPORT)
    reference = unpack(DUAL_REPORT)
    live = unpack(path("fresh"), MAXIMUM)["records"]
    dual = unpack(path("fresh", "dual"))["records"]
    first = unpack(path("fresh", "dual-v1"))["records"]
    keys = {r.key for r in bank}
    require(
        set(dual) == set(first) == set(report["cases"]) == keys and len(bank) == len(keys) == 3040,
        "fresh inventory",
    )
    families = {s.order: s.family for s in services()}
    totals: Counter[str] = Counter()
    delta: Counter[str] = Counter()
    by_family: Counter[str] = Counter()
    lost = []
    rows = []
    for r in bank:
        k = r.key
        old = live["focus/" + k]
        bridge = live["bridge/" + k]
        new = dual[k]
        require(
            decision(old) == report["cases"][k]["focus"]
            and decision(bridge) == report["cases"][k]["bridge"],
            "focus trial drift",
        )
        diff = int(new["action"] == "ask") - int(old["action"] == "ask")
        focus = old.get("focus", {})
        joint = focus.get("joint")
        note = new.get("dual", {})
        extra = bool(note.get("expanded"))
        forward = "peak" in note
        external = group(r) in EXTERNAL
        totals["added_reads"] += extra
        totals["added_negative"] += extra and not r.gold
        totals["old_ask"] += r.gold and old["action"] == "ask"
        totals["new_ask"] += r.gold and new["action"] == "ask"
        totals["first_ask"] += r.gold and first[k]["action"] == "ask"
        totals["first_mistakes"] += not r.gold and first[k]["action"] == "ask"
        totals["old_errors"] += not r.gold and old["action"] == "ask"
        totals["new_errors"] += not r.gold and new["action"] == "ask"
        totals["forward"] += forward
        totals["forward_negative"] += forward and not r.gold
        totals["forward_veto_positive"] += r.gold and note.get("veto") == "forward_intrusion"
        totals["direct_ask"] += r.gold and new["action"] == "ask" and not note
        totals["external"] += external
        totals["external_calls"] += external and new["calls"]
        totals["external_dual"] += external and bool(note)
        totals["old_calls"] += old["calls"]
        totals["new_calls"] += new["calls"]
        if joint and not focus["agreement"]["reason"]:
            totals["joint_eligible"] += 1
            totals["joint_negative"] += not r.gold
            totals["joint_veto"] += bool(joint["reason"])
        if r.gold:
            delta[r.group] += diff
            for label, d in (("before", old), ("after", new)):
                by_family[f"{families[r.order]}|{r.lang}|{label}"] += d["action"] == "ask"
            if diff < 0:
                lost.append(k)
            if diff > 0:
                reason = "expansion" if extra else "joint_reopened"
                require(extra or focus.get("veto") == "unconfirmed_fault", "unknown recovery")
                totals[reason] += 1
        rows.append(
            dict(
                key=k,
                message=r.message,
                lang=r.lang,
                group=r.group,
                kind=group(r),
                label="positive" if r.gold else "negative",
                before=decision(old),
                after=decision(new),
                peak=note.get("peak"),
                expanded=extra,
                prior=decision(bridge),
                joint=joint and joint["reason"],
            )
        )
    require(
        dict(by_family) == reference["positive_families"] and len(delta) == 40, "business totals"
    )
    totals.update(
        wins=sum(x > 0 for x in delta.values()),
        ties=sum(x == 0 for x in delta.values()),
        losses=sum(x < 0 for x in delta.values()),
        lost=len(lost),
    )
    table: dict[str, Any] = {}
    for f in FAMILIES:
        table[f] = {
            lang: [by_family[f"{f}|{lang}|{label}"] for label in ("before", "after")]
            for lang in ("zh", "en")
        }
    return dict(totals=dict(totals), families=table, delta=dict(delta), lost=lost, rows=rows)


if __name__ == "__main__":
    data = review()
    print(data["totals"], data["families"], data["lost"])
    print(
        "Partial development controls",
        Counter((d["lang"], d["reason"]) for d in controls().values()),
    )
