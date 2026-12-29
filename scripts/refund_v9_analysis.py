"""Post-study diagnostics only. Never select a threshold from the evaluation set."""

from __future__ import annotations

import argparse
from typing import Any

from llmguard.amount_intake import polite_amount
from llmguard.guard import Ticket
from scripts.refund_clarify_collect import check, digest, load, save, unpack
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_v7_collect import validate_capture as check_old
from scripts.refund_v7_eval import calibrate as old_calibrate
from scripts.refund_v9_collect import FOLDER, NEW, PRIOR, validate_capture, verify
from scripts.refund_v9_data import LABELS, scenes
from scripts.refund_v9_demo import dialogue
from scripts.refund_v9_dialogue import BRANCHES, group
from scripts.refund_v9_eval import PHASES, calibrate, metrics


def scores(records, head):
    return {
        k: logit(head, unpack(v["out"]))
        for k, v in records.items()
        if k.rsplit("-", 1)[-1] in LABELS or k.endswith("-cost")
    }


def ranking(raw):
    # Half credit for exact ties. Compare all pairs, then pairs from the same group.
    positive = [s for k, s in raw.items() if k.endswith("-chosen")]
    negative = [s for k, s in raw.items() if not k.endswith("-chosen")]
    check(len(positive) == 48 and len(negative) == 144, "class counts")
    all_pairs = sum((a > b) + 0.5 * (a == b) for a in positive for b in negative)
    matched = sum(
        raw[k.rsplit("-", 1)[0] + "-chosen"] > s
        for k, s in raw.items()
        if not k.endswith("-chosen")
    )
    return dict(auc=round(all_pairs / len(positive) / len(negative), 6), matched=matched)


def crossed(report, lock, heads):
    prior_lock = load(PRIOR / "lock.json.gz")
    prior_heads = load(PRIOR / "heads.json.gz")
    old = load(PRIOR / "compact-fit.json.gz")
    new = load(FOLDER / "base-fit.json.gz")
    check_old(old, prior_lock, "compact", "fit", None)
    validate_capture(new, lock, "base", "fit", None)
    check(
        old["summary"]
        and new["summary"]
        and prior_lock["spec"]["weights"]["base"] == lock["spec"]["weights"]["base"],
        "same encoder",
    )
    check(
        digest(old) == prior_heads["arms"]["compact"]["source"]
        and digest(new) == heads["arms"]["base"]["source"],
        "fit provenance",
    )
    model = {"v7": prior_heads["arms"]["compact"], "v9": heads["arms"]["base"]}
    result: dict[str, Any] = {}
    cache: dict[Any, Any] = {}
    cases = scenes()
    for phase in PHASES:
        doc = load(FOLDER / f"base-{phase}.json.gz")
        validate_capture(doc, lock, "base", phase, heads)
        check(report["sources"][phase]["base"] == digest(doc), "test input")
        result[phase] = {}
        for train, m in model.items():
            test = scores(doc["records"], m["head"])
            for cal, source, choose in (("v7", old, old_calibrate), ("v9", new, calibrate)):
                subset = {k: v for k, v in source["records"].items() if k.startswith("cal")}
                selected = choose(scores(subset, m["head"]))
                threshold = selected["threshold"]
                raw = dict(report["arms"]["base"][phase]["raw"])
                raw.update(
                    {k: int(threshold is not None and v >= threshold) for k, v in test.items()}
                )
                groups = [group(c, raw, cache) for c in cases]
                counts = metrics(groups, raw)
                if train == cal:
                    original = report["arms"]["base" if train == "v9" else "oldbase"][phase]
                    check(
                        selected == m["selected"]
                        and raw == original["raw"]
                        and counts == original["overall"],
                        "diagonal",
                    )
                result[phase][train + "_" + cal] = dict(
                    selection=selected, metrics=counts, rank=ranking(test)
                )
        for arm in NEW:
            doc = load(FOLDER / f"{arm}-{phase}.json.gz")
            validate_capture(doc, lock, arm, phase, heads)
            check(report["sources"][phase][arm] == digest(doc), "adapter record")
            result[phase][arm] = ranking(scores(doc["records"], heads["arms"][arm]["head"]))
    return result


def modal(report):
    result: dict[str, Any] = {}
    cases = scenes()
    changed = [c for c in cases if polite_amount(c.messages["request"])]
    check(
        len(changed) == 4 and not any(polite_amount(c.messages["background"]) for c in cases),
        "modal scope",
    )
    for phase in PHASES:
        result[phase] = {}
        for name, item in report["arms"].items():
            run = item[phase]
            raw = run["raw"]
            prior = run["overall"]
            totals = {k: prior[k] for k in ("asked", "sent", "complete")}
            totals.update({k: prior["confirmed"][k] for k in LABELS[1:]})
            records = []
            for c in changed:
                before = next(r for r in run["groups"] if r["key"] == c.key)
                check(
                    not before["complete"] and not before["branches"]["chosen"]["called"],
                    "unexpected previous exposure",
                )
                choices = {k: raw[c.key + "-" + k] for k in ("request", *LABELS)}

                def choose(t, choices=choices):
                    if choices["request"] is None:
                        raise ValueError("invalid")
                    return bool(choices["request"])

                traces: dict[str, Any] = {}
                for kind in BRANCHES[1:]:

                    def answer(t, choices=choices, kind=kind):
                        if choices.get(kind) is None:
                            raise ValueError("invalid")
                        return bool(choices[kind])

                    r = dialogue(
                        Ticket("MAIN", c.order, c.cents),
                        c.messages["request"],
                        c.messages[kind],
                        c.messages["refund"] if kind == "chosen" else None,
                        choose,
                        answer,
                        modal=True,
                    )
                    check(
                        not r["receipts"] and (kind == "chosen" or "reissued" not in r["events"]),
                        "unauthorized effect",
                    )
                    traces[kind] = dict(
                        asked="clarification" in r["events"],
                        calls=r["calls"],
                        suggested=bool(r["advice"] and r["advice"]["confirm"]),
                        sent=r["next"] == "review",
                        events=r["events"],
                    )
                sent = traces["chosen"]["sent"]
                complete = (
                    sent
                    and before["branches"]["background"]["correct"]
                    and not any(row["suggested"] for k, row in traces.items() if k != "chosen")
                )
                totals["asked"] += traces["chosen"]["asked"]
                totals["sent"] += sent
                totals["complete"] += complete
                for k in LABELS[1:]:
                    totals[k] += traces[k]["suggested"]
                records.append(dict(key=c.key, branches=traces, complete=complete))
            result[phase][name] = dict(totals=totals, affected=records)
    return result


def analyze():
    lock = load(FOLDER / "lock.json.gz")
    verify(lock)
    heads = load(FOLDER / "heads.json.gz")
    report = load(FOLDER / "report.json.gz")
    check(report["heads"] == digest(heads) and report["lock"] == digest(lock), "study")
    return dict(report=digest(report), crossed=crossed(report, lock, heads), modal=modal(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("report", "verify"))
    args = p.parse_args()
    result = analyze()
    target = FOLDER / "analysis.json.gz"
    if args.phase == "report":
        save(target, result)
    else:
        check(digest(result) == digest(load(target)), "post-study drift")
    for name, row in result["crossed"]["first"].items():
        print(name, row)
    for name, row in result["modal"]["first"].items():
        print(name, row["totals"])
    print("post-study", digest(result))
