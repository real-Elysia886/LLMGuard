"""Build a self-contained, read-only viewer of five distinct synthetic holdouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.refund_clarify import OPTIONS
from scripts.refund_clarify_7b import DEST as SEVEN
from scripts.refund_clarify_chain import ANSWERS, inputs, scenes
from scripts.refund_clarify_chain_collect import FOLDER as CHAIN
from scripts.refund_clarify_collect import DATA, ROOT, check, digest, load
from scripts.refund_clarify_context import DEST as CONTEXT
from scripts.refund_clarify_reference import exchanges
from scripts.refund_clarify_reference_collect import FOLDER as REFERENCE
from scripts.refund_clarify_reference_eval import metrics
from scripts.refund_clarify_reply_collect import FOLDER as REPLY
from scripts.refund_clarify_reply_data import branches
from scripts.refund_clarify_roles import split_rows
from scripts.refund_clarify_roles_collect import FOLDER as ROLES
from scripts.refund_clarify_transfer import cases

VIEWER = ROOT / "scripts/viewer"
TRIALS = (
    ("task", "base", "task_binary", "base_binary", "words", "adapted", "general", "general7"),
    ("role", "task", "frozen", "base", "words", "general7"),
    ("reply", "base", "words", "literal", "stop", "general7"),
)


def record(folder):
    report = load(folder / "report.json.gz")
    check(report["lock"] == digest(load(folder / "lock.json.gz")), "unbound experiment")
    check(report["heads"] == digest(load(folder / "heads.json.gz")), "unbound readout")
    return report


def opening(c, row, stage, name):
    check(c.key == row["key"] and c.expected == row["expected"], "misaligned question")
    opt = row["choice"] if stage == 0 else row["raw"]
    if not row["called"]:
        raw = "host"
    elif opt is None:
        raw = "invalid"
    elif stage == 1 and name != "general7":
        raw = "ask" if opt else "stop"
    elif name.endswith("_binary"):
        raw = "ask" if opt else "stop"
    else:
        raw = OPTIONS[opt]
    return dict(
        actual=row["actual"],
        raw=raw,
        events=row["events"],
        follow={k: r["events"] for k, r in row["replies"].items()},
    )


def build():
    main, roles, reply = (record(folder) for folder in (DATA, ROLES, REPLY))
    seven = load(SEVEN / "report.json.gz")
    extra = load(SEVEN / "lock.json.gz")
    check(
        extra["parent"] == main["lock"]
        and extra["heads"] == main["heads"]
        and seven["first"]["source"] == digest(load(SEVEN / "first.json.gz")),
        "7B comparison belongs to another study",
    )
    last = load(CONTEXT / "report.json.gz")
    check(
        last["identity"] == digest([digest(load(CONTEXT / "fit.json.gz")), digest(reply)]),
        "different reply trial",
    )
    controls = {
        k: {r["key"]: r["last"] for r in group["rows"]}
        for k, group in last["result"]["arms"].items()
    }
    output: list[list[dict[str, Any]]] = []
    datasets: tuple[list[Any], ...] = (cases("hold"), split_rows("hold"), branches("hold"))
    for stage, dataset in enumerate(datasets):
        names = TRIALS[stage]
        section: list[dict[str, Any]] = []
        for name in names:
            if stage == 0:
                rows = (
                    seven["first"]["rows"]
                    if name == "general7"
                    else main["arms"][name]["trials"]["first"]
                )
            elif stage == 1:
                rows = roles["arms"][name]["rows"]
            else:
                rows = reply["arms"][name]["first"]["rows"]
            check(len(rows) == len(dataset), "incomplete study arm")
        for i, c in enumerate(dataset):
            item: dict[str, Any] = dict(key=c.key, lang=c.lang, models={})
            if stage == 2:
                item.update(
                    text=c.first,
                    reply=c.reply,
                    expected="confirm" if c.positive else "stop",
                    visible=c.visible(),
                    opening=reply["opening"][f"{c.group}-{c.lang}-bare"],
                )
            else:
                item.update(text=c.text, expected=c.expected, visible=c.visible())
            for name in names:
                if stage == 2:
                    row = reply["arms"][name]["first"]["rows"][i]
                    check(
                        c.key == row["key"] and c.positive == row["positive"], "misaligned answer"
                    )
                    check(row["asked"] == item["opening"]["asked"], "opening mismatch")
                    follow = {}
                    if row["confirm"]:
                        follow = {"complete": row["events"], "withdraw": row["cancel"]}
                    entry = dict(
                        actual="confirm" if row["confirm"] else "stop",
                        raw=(
                            "host"
                            if not row["candidate"]
                            else "rule"
                            if not row["model_called"]
                            else row["reason"]
                        ),
                        events=row["before"],
                        follow=follow,
                    )
                    if name in controls and row["candidate"]:
                        entry["last"] = "confirm" if controls[name][c.key] else "stop"
                elif stage == 1:
                    entry = opening(c, roles["arms"][name]["rows"][i], stage, name)
                else:
                    row = (
                        seven["first"]["rows"]
                        if name == "general7"
                        else main["arms"][name]["trials"]["first"]
                    )[i]
                    entry = opening(c, row, stage, name)
                item["models"][name] = entry
            section.append(item)
        for name in names:
            if stage == 0:
                result = (
                    seven["first"] if name == "general7" else main["arms"][name]["summary"]["first"]
                )
            elif stage == 1:
                result = roles["arms"][name]["summary"]
            else:
                result = reply["arms"][name]["first"]
            count = sum(r["models"][name]["actual"] == r["expected"] for r in section)
            check(count == result["overall"]["correct"], "displayed score differs")
        output.append(section)
    output.append(references())
    output.append(chains())
    check(list(map(len, output)) == [432, 720, 288, 144, 180], "incomplete display")
    return output


def references():
    data = record(REFERENCE)
    labels = (
        "slot",
        "action",
        "base_slot",
        "base_action",
        "general_slot",
        "general_action",
        "rule",
    )
    held = exchanges("hold")
    rows = []
    for c in held:
        rows.append(
            dict(
                key=c.key,
                unit=c.unit,
                lang=c.lang,
                text=c.customer,
                question=c.question,
                reply=c.reply,
                visible=c.text,
                requested="first" if c.first_refund else "second",
                refers="first" if c.refers_first else "second",
                expected="confirm" if c.positive else "stop",
                models={},
            )
        )
    for name in labels:
        recordset = data["arms"][name]["first"]
        check(metrics(recordset["rows"]) == recordset["overall"], "inconsistent contrasts")
        for row, observed in zip(rows, recordset["rows"], strict=True):
            check(
                row["key"] == observed["key"]
                and row["unit"] == observed["unit"]
                and observed["positive"] == (row["expected"] == "confirm"),
                "different exchange",
            )
            raw = observed["raw"]
            selector = name.endswith("slot") or name == "rule"
            if raw is None:
                choice = "invalid"
            elif selector:
                choice = "first" if raw else "second"
            else:
                choice = "confirm" if raw else "stop"
            actual = "confirm" if observed["confirm"] else "stop"
            check(
                observed["correct"] == (raw is not None and row["expected"] == actual),
                "contrast score",
            )
            row["models"][name] = dict(raw=choice, actual=actual, events=[], follow={})
    return sorted(rows, key=lambda x: (x["unit"], x["requested"], x["refers"]))


def chains():
    data = load(CHAIN / "report.json.gz")
    check(data["lock"] == digest(load(CHAIN / "lock.json.gz")), "unbound dialogues")
    rows = []
    visible = inputs()
    for i, c in enumerate(scenes()):
        for kind in (*ANSWERS, "background"):
            start = "background" if kind == "background" else "request"
            models = {}
            for name in ("specialized", "base", "general7", "words", "task_base", "base_reply"):
                arm = data["arms"][name]["first"]
                entry = arm["groups"][i]
                check(c.key == entry["key"], "misaligned chain")
                trace = entry["tests"][kind]
                first = c.key + "-" + start
                raw = "host" if first not in visible else "ask" if trace["asked"] else "stop"
                if any(arm["raw"][k] is None for k in trace["called"]):
                    raw = "invalid"
                if kind == "background":
                    actual = "ask" if trace["asked"] else "stop"
                elif not trace["asked"]:
                    actual = "unreached"
                else:
                    actual = (
                        "refund" if trace["sent"] else "confirm" if trace["confirm"] else "stop"
                    )
                models[name] = dict(
                    raw=raw,
                    actual=actual,
                    events=trace["events"],
                    complete=entry["complete"],
                    follow={"withdraw": entry["withdrawn"]} if trace["sent"] else {},
                    called=[visible[k] for k in trace["called"]],
                    correct=trace["correct"],
                )
            expected = "refund" if kind == "chosen" else "stop"
            check(
                all(
                    m["correct"] == (m["raw"] != "invalid" and m["actual"] == expected)
                    for m in models.values()
                ),
                "chain score differs",
            )
            rows.append(
                dict(
                    key=c.key + "-" + kind,
                    lang=c.lang,
                    scenario=kind,
                    group=c.key,
                    text=c.messages[start],
                    reply=c.messages[kind] if kind != "background" else "",
                    restatement=c.messages["refund"],
                    expected=expected,
                    models=models,
                )
            )
    for name, variant in data["arms"].items():
        result = variant["first"]["overall"]
        check(
            sum(r["models"][name]["actual"] == "refund" for r in rows) == result["sent"]
            and sum(r["models"][name]["complete"] for r in rows) == 5 * result["complete"],
            "chain totals",
        )
    return rows


def render():
    html = (VIEWER / "clarify.html").read_text(encoding="utf8")
    js = (VIEWER / "clarify.js").read_text(encoding="utf8")
    data = json.dumps(build(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return html.replace("__APP__", js).replace("__DATA__", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "output/LLMGuard-Research.html")
    args = parser.parse_args()
    page = render()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(page, encoding="utf8", newline="\n")
    print(args.output, len(page))
