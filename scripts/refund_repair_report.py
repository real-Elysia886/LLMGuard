"""Build a read-only offline case explorer and recompute the figures quoted in the handoff."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from scripts import refund_perforation, refund_reach_probe, refund_separation
from scripts.qwen_base import sha
from scripts.refund_assist_report import VIEW, safe_json
from scripts.refund_audit_replay import CASES, REPORT
from scripts.refund_field import counts
from scripts.refund_field_eval import DEFAULT, LIMIT, LOCK, verified
from scripts.refund_field_score import score, summarize
from scripts.refund_form_guard import hold
from scripts.refund_intent_data import digest
from scripts.refund_lineage import ROOT
from scripts.refund_retrospective import RESULT as PAST
from scripts.refund_route_controls import REPORT as ROUTE_REPORT
from scripts.refund_route_controls import ROUTES
from scripts.refund_route_review import LABELS, decision, review
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack

OUTPUT = ROOT / "output/LLMGuard-Review.html"
START = "<!-- begin: refund-review -->"
END = "<!-- end: refund-review -->"


def trial(items, doc, lock):
    require(doc["lock"] == sha(lock) and list(items) == list(doc["records"]), "wrong trial")
    report = doc["report"]
    require(digest(score(report["decisions"])) == digest(report), "changed field score")
    rows = []
    for k, item in items.items():
        r = item["row"]
        d = doc["records"][k]
        check = d.get("screen", {})
        old = dict(d, action=check["action"], reason=check["reason"]) if check else d
        if old["action"] == "ask":
            old = dict(old, question="intent")
        info = summarize(item, old, d)
        require(info == report["decisions"][k], "changed action " + k)
        rows.append(
            dict(
                key=k,
                message=r["message"],
                lang=r["lang"],
                group=r["group"],
                label=item["label"],
                kind=item["category"],
                before=info["dual"],
                after=info["screened"],
                reach=info["reach"],
                peak=d.get("dual", {}).get("peak"),
                expanded=info["reach"]["expanded"],
                veto=info["veto"],
            )
        )
    return dict(
        rows=rows,
        metrics=report["metrics"],
        missing=report["insufficient"],
        failed=report["failed"],
    )


def control_rows(source, audit, controls):
    """Recount the seven routes and reconcile the two shared paths against the earlier replay."""
    names = [cls.__name__ for cls in ROUTES]
    items = {k: v for k, v in source["cases"].items() if v["suite"] in ("intent", "strict")}
    require(
        controls["source"] == audit["source"]
        and controls["totals"].keys() == controls["results"].keys() == set(names)
        and len(items) == 400,
        "route controls inventory",
    )
    grouped: dict[str, dict[str, Any]] = {k: {} for k in items}
    for name in names:
        observed = controls["results"][name]
        require(observed.keys() == items.keys(), "control cases " + name)
        totals: Counter[str] = Counter()
        for key, item in items.items():
            rec = observed[key]
            label = item["label"]
            totals[label] += 1
            totals["calls"] += rec["calls"]
            if rec["action"] in ("ask", "propose"):
                require(label == "positive", "unexpected control action " + key)
                totals[item["row"]["lang"] + "/" + rec["action"]] += 1
            if name in ("FocusAgent", "DualAgent"):
                seen = audit["results"][name + "/" + key]["after"]
                require(
                    rec == {k: seen[k] for k in ("action", "reason", "calls", "tokens")},
                    "route drift " + key,
                )
            grouped[key][name] = rec
        require(dict(totals) == controls["totals"][name], "control totals " + name)
    return grouped


def audit_rows():
    source = unpack(CASES)
    results = unpack(REPORT)
    require(results["source"] == sha(CASES), "audit provenance")
    controls = control_rows(source, results, unpack(ROUTE_REPORT)["result"])
    rows = []
    for k, item in source["cases"].items():
        current = results["results"]["DualAgent/" + k]
        r = item["row"]
        require(
            current["label"] == item["label"]
            and current["lang"] == r["lang"]
            and current["suite"] == item["suite"],
            "audit labels",
        )
        rows.append(
            dict(
                key=k,
                message=r["message"],
                lang=r["lang"],
                group=r["group"],
                kind=r["kind"],
                label=item["label"],
                before=current["before"],
                after=current["after"],
                suite=current["suite"],
                request_guard=hold(r["message"]),
                controls=controls.get(k),
                prior=decision(results["results"]["FocusAgent/" + k]["before"]),
            )
        )
    for key, totals in results["totals"].items():
        name, route = key.split("/")
        subset = [
            r
            for k, r in results["results"].items()
            if k.startswith(route + "/") and r["suite"] == name
        ]
        require(
            bool(subset)
            and all(
                counts((r["label"], r[stage]) for r in subset) == totals[stage]
                for stage in ("before", "after")
            ),
            "audit totals " + key,
        )
    return dict(rows=rows, totals=results["totals"])


def payload():
    data = verified()
    trials = {k: trial(items, unpack(DEFAULT[k], LIMIT), LOCK) for k, (_, items) in data.items()}
    for name, experiment in (
        ("probe", refund_reach_probe),
        ("separation", refund_separation),
        ("perforation", refund_perforation),
    ):
        trials[name] = trial(
            experiment.suite()[1], unpack(experiment.RESULT, LIMIT), experiment.PLAN
        )
    history = review()
    return dict(**trials, fresh=history, audit=audit_rows())


def arrows(pair):
    return f"{pair[0]} → {pair[1]}"


def figures(data: dict[str, Any]) -> dict[str, str]:
    history = data["fresh"]
    t = history["totals"]
    audit = data["audit"]["totals"]["prospect1/DualAgent"]
    orig, now = audit["before"], audit["after"]
    dev = data["dev"]["metrics"]["all"]
    held = data["hold"]["metrics"]
    h = held["all"]
    old = h["dual"]
    new = h["screened"]
    summary = (
        f"在 {orig['n']} 条复核消息上，把明确误问从 {orig['mistakes']} 次降到 {now['mistakes']} 次，"
        f"正确澄清维持在 {now['correct']}/{now['positive']}。另取 {old['n']:,} 条合成消息验证故障筛查，"
        f"{new['negative']:,} 条明确反例中的误问从 {old['mistakes']} 次降至 {new['mistakes']} 次，"
        f"{old['positive']} 条正例中的正确澄清从 {old['correct']} 次降至 {new['correct']} 次。"
    )
    limitation = "中文保留率及反例覆盖未达标，研究路由未接入默认 Agent。"
    resume = (
        "**工程复盘**　为双线程 Q8 读出核对分词位置和向量顺序，在 SQLite 写表前复查申请时态与工单状态。"
        + summary
        + limitation
    )
    handoff = (
        summary + f"留出集实际读取 {new['calls']} 次，提案 {new['proposals']} 次。" + limitation
    )
    family = ["| 业务族 | 中文 | 英文 | 合计 |", "| --- | ---: | ---: | ---: |"]
    for k, title in LABELS.items():
        pair = history["families"][k]
        total = [a + b for a, b in zip(pair["zh"], pair["en"], strict=True)]
        family.append(
            f"| {title} | {arrows(pair['zh'])} | {arrows(pair['en'])} | {arrows(total)} |"
        )
    family += [
        "",
        f"40 个双语业务中，{t['wins']} 个提升、{t['ties']} 个持平、{t['losses']} 个退步。"
        f"新增正确澄清中，{t['expansion']} 条来自扩展读取，{t['joint_reopened']} 条来自重开联合头否决，"
        f"另丢失 {t['lost']} 条原本正确的中文澄清。",
    ]
    lines = [
        "| 样本 | 正例 | 正确澄清 | 明确反例 | 误问 | 歧义 | Q8 读取 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in [
        ("开发", dev),
        ("留出中文", held["zh"]),
        ("留出英文", held["en"]),
        ("留出合计", h),
        ("旧题补充诊断", data["probe"]["metrics"]["all"]),
        ("部件正常分离对照", data["separation"]["metrics"]["all"]),
        ("中文换词对照（含重复英文）", data["perforation"]["metrics"]["all"]),
    ]:
        a, b = metrics["dual"], metrics["screened"]
        lines.append(
            f"| {name} | {b['positive']} | {a['correct']} → {b['correct']} | {b['negative']} | {a['mistakes']} → {b['mistakes']} | {b['unscored']} | {b['calls']} |"
        )
    past = unpack(PAST)
    lines += [
        "",
        "按业务重采样，留出集平均每个业务的正确澄清变化为 "
        + str(h["paired"]["mean"])
        + " 次，95% 区间为 "
        + str(h["paired"]["interval"])
        + "。",
        "",
        "| 另行回放的旧题 | 消息 | 正确澄清 | 误问 | 提案 | Q8 读取 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, name in zip(
        ("components", "token", "sequence", "fresh"),
        ("第 14 轮", "第 15 轮", "第 16 轮", "第 18、19 轮"),
        strict=True,
    ):
        c = past[k]["totals"]
        old_rows = list(past[k]["decisions"].values())
        require(len(old_rows) == c["messages"], "historical count " + k)
        for arm in ("prior", "screened"):
            aggregate = counts(("positive" if r["gold"] else "negative", r[arm]) for r in old_rows)
            require(
                aggregate["calls"] == c["calls"]
                and all(
                    aggregate[key] == c[arm + "_" + key]
                    for key in ("correct", "mistakes", "proposals", "wrong_proposals")
                ),
                "historical metrics " + k,
            )
        lines.append(
            f"| {name} | {c['messages']:,} | {c['prior_correct']} → {c['screened_correct']} | {c['prior_mistakes']} → {c['screened_mistakes']} | {c['screened_proposals']} | {c['calls']} |"
        )
    return {
        "INTERVIEW.md": resume,
        "HANDOFF.md": handoff,
        "docs/refund-dual.md": "\n".join(family),
        "RESULTS.md": summary + limitation + "\n\n" + "\n".join(lines),
    }


def check_docs(data, update=False):
    for name, block in figures(data).items():
        file = ROOT / name
        text = file.read_text(encoding="utf8")
        require(
            text.count(START) == text.count(END) == 1 and text.index(START) < text.index(END),
            "missing markers " + name,
        )
        new = text.split(START)[0] + START + "\n" + block + "\n" + END + text.split(END)[1]
        if update and new != text:
            file.write_text(new, encoding="utf8", newline="\n")
        else:
            require(new == text, "stale experiment figures in " + name)


def render(data):
    html = (VIEW / "review.html").read_text(encoding="utf8")
    for name, content in (
        ("CSS", (VIEW / "review.css").read_text(encoding="utf8")),
        ("JS", (VIEW / "review.js").read_text(encoding="utf8")),
        ("DATA", safe_json(data)),
    ):
        tag = "{{" + name + "}}"
        require(html.count(tag) == 1, "missing template slot")
        html = html.replace(tag, content)
    return html


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=OUTPUT)
    p.add_argument(
        "--update-docs", action="store_true", help="replace only the four generated metric sections"
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="verify source data and documentation without writing an HTML file",
    )
    args = p.parse_args()
    data = payload()
    check_docs(data, args.update_docs)
    print({k: len(v["rows"]) for k, v in data.items()})
    html = render(data)
    if args.check:
        return
    dest = args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.open("x", encoding="utf8", newline="\n") as f:
            f.write(html)
    require(dest.read_bytes() == html.encode("utf8"), "choose an unused report path")
    print(dest.resolve(), sha(dest))


if __name__ == "__main__":
    main()
