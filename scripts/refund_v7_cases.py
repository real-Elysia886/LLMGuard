"""Create portable dialogue cards and a paired error table from the archived observations."""

from __future__ import annotations

import argparse
import csv
import json
from difflib import SequenceMatcher
from pathlib import Path

from scripts.refund_clarify_chain_collect import opening
from scripts.refund_clarify_collect import ROOT, check, digest, load, unpack
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_v7_collect import FOLDER
from scripts.refund_v7_context import OUT, evaluate
from scripts.refund_v7_data import NAMES, compact, samples, scenes
from scripts.refund_v7_eval import compare

DISPLAY = {
    "compact": "首问专项 + 末句基座",
    "s411": "首问专项 + LoRA 411",
    "s587": "首问专项 + LoRA 587",
    "s941": "首问专项 + LoRA 941",
    "general7": "两步 7B",
    "shared7": "首问专项 + 7B 全文",
    "last7": "首问专项 + 7B 末句",
    "words": "首问专项 + 字词头",
    "previous": "首问专项 + 旧回复专项",
    "full": "首问专项 + 全文基座",
    "base_both": "基座首问 + 全文基座",
    "base_short": "基座首问 + LoRA 411",
    "form": "仅接受完整重述",
}
PHASES = ("first", "repeat")
BRANCHES = ("chosen", "cost", "background", "mismatch", "cancel")


def nearest():
    """Character similarity is descriptive only. Preserve punctuation and placeholders."""
    prior = {
        k: compact(t).casefold() for p in ("train", "dev", "cal") for k, t in samples(p).items()
    }
    result = {}
    for k, t in samples("hold").items():
        if opening(k):
            continue
        text = compact(t).casefold()
        ratio, key = max(
            (SequenceMatcher(None, text, x, autojunk=False).ratio(), key)
            for key, x in prior.items()
        )
        result[k] = dict(ratio=round(ratio, 6), key=key, nearest=prior[key], text=text)
    return result


def tables():
    primary = load(FOLDER / "report.json.gz")
    matched = load(OUT / "report.json.gz")
    check(digest(matched) == digest(evaluate()), "diagnostic changed")
    data = dict(**primary["arms"], last7=matched)
    check(data.keys() == DISPLAY.keys(), "missing reader")
    similar = nearest()
    comparisons = {
        name: compare(data["compact"]["first"]["groups"], data[name]["first"]["groups"])
        for name in DISPLAY
        if name != "compact"
    }
    cards = []
    for idx, c in enumerate(scenes("hold")):
        names = NAMES[-20:][idx // 3]
        check(names[0] in c.messages["request"] or names[1] in c.messages["request"], c.key)
        record = dict(
            key=c.key,
            lang=c.lang,
            business=names[0],
            messages=c.messages,
            similar={kind: similar[c.key + "-" + kind] for kind in ("chosen", "cost")},
            routes={},
        )
        for name in DISPLAY:
            runs = {}
            for p in PHASES:
                item = data[name][p]
                g = item["groups"][idx]
                check(g["key"] == c.key, "unaligned comparison")
                picks = {
                    key: item["raw"][c.key + "-" + key]
                    for key in ("request", "background", "chosen", "cost")
                }
                runs[p] = dict(complete=g["complete"], tests=g["tests"], picks=picks)
            record["routes"][name] = runs
        cards.append(record)
    return dict(
        names=DISPLAY,
        cards=cards,
        paired=comparisons,
        primary=digest(primary),
        matched=digest(matched),
    )


def flatten(cards):
    for c in cards:
        for name, route in c["routes"].items():
            for phase, r in route.items():
                for key in BRANCHES:
                    t = r["tests"][key]
                    raw = r["picks"]
                    yield dict(
                        key=c["key"],
                        language=c["lang"],
                        business=c["business"],
                        model=name,
                        phase=phase,
                        branch=key,
                        first=c["messages"]["background" if key == "background" else "request"],
                        reply=c["messages"][key] if key != "background" else "",
                        opening_choice=raw["background" if key == "background" else "request"],
                        offline_answer=raw.get(key) if key in ("chosen", "cost") else None,
                        reached_answer=len(t["called"]) > 1,
                        asked=t["asked"],
                        confirm=t["confirm"],
                        sent=t["sent"],
                        correct=t["correct"],
                        complete=r["complete"],
                        events=" / ".join(t["events"]),
                        similarity=c["similar"].get(key, {}).get("ratio"),
                    )


def separation():
    """Post-study rank diagnostic only. Do not select a new threshold on these data."""
    heads = load(FOLDER / "heads.json.gz")["arms"]
    for arm in ("compact", "s411", "s587", "s941"):
        head = heads[arm]
        threshold = head["selected"]["threshold"]
        for phase in PHASES:
            records = load(FOLDER / f"{arm}-{phase}.json.gz")["records"]
            for key, row in records.items():
                score = logit(head["head"], unpack(row["out"]))
                yield dict(
                    reader=arm,
                    phase=phase,
                    key=key,
                    score=score,
                    threshold=threshold,
                    selected=int(score >= threshold),
                    expected=int(key.endswith("-chosen")),
                )


def build(directory: Path):
    data = tables()
    directory.mkdir(exist_ok=True, parents=True)
    scores = list(separation())
    check(len(scores) == 4 * 2 * 120, "missing scores")
    with (directory / "v7-scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    rows = list(flatten(data["cards"]))
    check(len(rows) == 60 * 13 * 2 * 5, "missing records")
    with (directory / "v7-cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    viewer = ROOT / "scripts/viewer"
    page = (viewer / "v7.html").read_text("utf8")
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = page.replace("__SCRIPT__", (viewer / "v7.js").read_text("utf8")).replace(
        "__DATA__", body
    )
    (directory / "v7.html").write_text(page, encoding="utf8")
    (directory / "v7-pairs.json").write_text(json.dumps(data["paired"], indent=2), encoding="utf8")
    print(len(rows), digest(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "output/amount-v7")
    build(p.parse_args().output)
