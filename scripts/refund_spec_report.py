"""Create a standalone viewer for the paired product trial, with evidence-linked summaries."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.qwen_base import sha
from scripts.refund_assist_report import safe_json
from scripts.refund_field import outcome
from scripts.refund_intent_data import digest
from scripts.refund_lineage import ROOT
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require
from scripts.refund_spec_eval import (
    LOCK,
    REPORT,
    summarize,
    unpack,
    validate_runtime,
    verified,
)
from scripts.refund_token_replay import callbacks

OUTPUT = Path("output/LLMGuard-Spec.html")
START = "<!-- begin: product-controls -->"
END = "<!-- end: product-controls -->"


def collect(suite, doc):
    _, specs, items = suite
    report = doc["report"]
    decisions = report["decisions"]
    require(
        list(items) == list(decisions) == list(doc["records"])
        and digest(summarize(decisions)) == digest(report),
        "incomplete product report",
    )
    by_order = {s.listing.order: s for s in specs}
    pairs: dict[tuple[str, str, str], dict[str, Any]] = {}
    problems: Counter[str] = Counter()
    for key, item in items.items():
        r = Case(**item["row"])
        d = doc["records"][key]
        note = decisions[key]
        spec = by_order[r.order]
        design = spec.design.value
        before = dict(d)
        extra = before.pop("specification", None)
        if extra:
            before.update(action="ask", reason=extra["original"], question="intent")
        absent = dict(before)
        if extra:
            absent.update(action="review", reason="unknown_design")
            absent.pop("question")
        require(
            r.key == key
            and note["lang"] == r.lang
            and note["group"] == r.group
            and note["label"] == item["label"]
            and note["design"] == design
            and note["after"] == outcome(d)
            and note["before"] == outcome(before)
            and note["checked"] == bool(extra)
            and note["missing"] == outcome(absent)
            and note["missing"]["action"] not in ("ask", "propose")
            and (d["action"] == "ask") == (d.get("question") == "intent")
            and (d["action"] != "ask" or extra)
            and type(d["calls"]) is int
            and d["calls"] in (0, 1)
            and ("vector" in d)
            == ("sequence" in d)
            == ("position_binding" in d)
            == bool(d["calls"])
            and 0 <= d["tokens"] == d["calls"] * len(item["encoded"][0]) <= 128,
            "product row drift " + key,
        )
        if d["calls"]:
            t = d["sequence"]
            require(
                [t["ids"], t["offsets"]] == item["encoded"]
                and digest([r.text, t["ids"], t["offsets"]]) == item["binding"],
                "token drift " + key,
            )
            tokenize, read = callbacks(r, d, d["tokens"])
            observation = read(tokenize(r.text))
            observation.verify()
            if observation.saved is not None:
                observation.evidence(*observation.saved["span"])
        trace = dict(
            text=r.text,
            calls=d["calls"],
            tokens=d["tokens"],
            binding=d.get("position_binding"),
            peak=d.get("dual", {}).get("peak"),
        )
        index = r.group, r.lang, item["category"]
        pair = pairs.setdefault(
            index,
            dict(group=r.group, lang=r.lang, event=item["category"], part=spec.part, trace=trace),
        )
        require(
            pair["trace"] == trace and pair["part"] == spec.part and design not in pair,
            "defect descriptions were not matched",
        )
        reason = d["reason"]
        if reason == "context_guard":
            reason = d["focus"]["veto"]
        if r.gold and d["action"] != "ask":
            problems[reason] += 1
        pair[design] = dict(
            key=key,
            title=spec.listing.title,
            message=r.message,
            gold=r.gold,
            before=note["before"]["action"],
            after=note["after"]["action"],
            missing=note["missing"]["action"],
            reason=reason,
            checked=bool(extra),
        )
    require(
        len(pairs) == 96 and all({"durable", "breakaway"} <= p.keys() for p in pairs.values()),
        "partial pairs",
    )
    return dict(
        rows=list(pairs.values()),
        metrics=report["metrics"],
        failed=report["failed"],
        problems=dict(problems),
        lock=doc["lock"],
        source=sha(REPORT),
    )


def payload():
    doc = unpack(REPORT)
    validate_runtime(doc["runtime"])
    require(doc["lock"] == sha(LOCK), "product lock drift")
    return collect(verified(), doc)


def paragraph(data):
    a = data["metrics"]["all"]
    before, after = a["before"], a["after"]
    require(
        before["correct"] == after["correct"]
        and before["calls"] == after["calls"]
        and not data["failed"],
        "re-evaluate the product trial before quoting this summary",
    )
    return (
        f"在 {after['n']} 条双语合成消息中，宿主按订单和部件核对商品规格，"
        f"{after['negative']} 条反例中的误问从 {before['mistakes']} 次降至 {after['mistakes']} 次，"
        f"正确澄清保持 {after['correct']}/{after['positive']}，Q8 调用保持 {after['calls']} 次。"
        "两款商品共享脱敏句，判据依赖人工提供的商品规格。该实验仅覆盖特定破裂场景，未接入默认 Agent。"
    )


def check_docs(data, update=False):
    for name in ("HANDOFF.md", "INTERVIEW.md", "RESULTS.md", "docs/refund-spec.md"):
        path = ROOT / name
        text = path.read_text(encoding="utf8")
        require(
            text.count(START) == text.count(END) == 1 and text.index(START) < text.index(END), name
        )
        new = (
            text.split(START)[0] + START + "\n" + paragraph(data) + "\n" + END + text.split(END)[1]
        )
        if update and text != new:
            path.write_text(new, encoding="utf8", newline="\n")
        else:
            require(text == new, "stale product figures " + name)


def render(data):
    html = (ROOT / "scripts/viewer/spec.html").read_text(encoding="utf8")
    require(html.count("{{DATA}}") == 1, "template drift")
    return html.replace("{{DATA}}", safe_json(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    p.add_argument("--update-docs", action="store_true")
    args = p.parse_args()
    data = payload()
    check_docs(data, args.update_docs)
    body = render(data).encode("utf8")
    print(paragraph(data))
    if not args.check:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not args.output.exists():
            with args.output.open("xb") as stream:
                stream.write(body)
        require(args.output.read_bytes() == body, "choose another report path")
        print(args.output.resolve(), sha(args.output))


if __name__ == "__main__":
    main()
