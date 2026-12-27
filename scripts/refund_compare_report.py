"""Build a single offline dossier with both measured arms, every control and simulated receipt."""

from __future__ import annotations

import argparse
import base64
import gzip
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_assist_report import VIEW, flatten, safe_json, trials
from scripts.refund_compare import DATA, MANIFEST, STUDIES, trace, verify_files
from scripts.refund_compare_check import CHECK, verify_live
from scripts.refund_contrast_external import NOTICE as MASSIVE
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_handoff_check import slim
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_span_external import BITEXT_GROUPS, POSITIONS
from scripts.refund_span_rules import folded, slot_text
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import NOTICE as BITEXT

DEFAULT = Path("output/LLMGuard-Spans.html")
EXTRA = {
    13: POSITIONS + BITEXT_GROUPS,
    10: ("support", "embedded"),
    11: ("front", "middle", "back"),
    12: ("outside_first", "outside_inside", "outside_end"),
}


def check_counts(rows, report, arm):
    values = report["arms"][arm]
    count = Counter((x["gold"], x["variants"][arm][0]) for x in rows)
    require(
        len(rows) == values["n"]
        and sum(r["gold"] for r in rows) == values["positive"]
        and count[True, "ask"] == values["asked"]
        and count[True, "propose"] == values["correct"]
        and count[False, "ask"] == values["other_asks"]
        and count[False, "propose"] == values["wrong"],
        "changed counts " + arm,
    )


def observed(r, d, host):
    branches = trials(r, d, host)
    require(bool(branches), "unaccounted message")
    if not r.gold and d["action"] in ("ask", "propose"):
        require(r.key in host["consequences"], "missing outcome")
    return dict(**slim(d), ms=d["ms"], flows=branches, **trace(d))


def guard(r, rows):
    doc = {}
    for mode in ("states", "grants"):
        for k, data in rows[mode].get(r.key, {}).items():
            doc[mode + "_" + k] = dict(
                **flatten(data["audit"], r), outcome=data["outcome"], retry=data.get("retry")
            )
    return doc


def study(number, e, previews):
    data = unpack(e.TRIAL)
    doc = unpack(e.REPORT)
    host = unpack(e.HOST)
    races = read(e.RACE)
    require(
        data["plan"] == sha(e.LOCK) == doc["plan"]
        and doc["trial"] == digest(data)
        and races["source"] == sha(e.TRIAL)
        and all(host[k]["source"] == sha(e.TRIAL) for k in e.LIVE),
        "unbound observations",
    )
    items = e.catalog() if number > 10 else None
    groups = e.groups()
    rows = {}
    overlaps = {}
    for group, part in groups.items():
        for r in part:
            key = r.key
            require(key not in rows, "duplicate key")
            actual = {arm: data["live"][arm][key] for arm in e.LIVE}
            variants = doc["cases"][key]
            require(
                set(variants) == set(e.ARMS)
                and all(slim(d) == variants[a] for a, d in actual.items()),
                "decision mismatch",
            )
            require(previews[key]["reason"] == actual[e.LIVE[1]]["reason"], "read-only mismatch")
            rows[key] = dict(
                id=key,
                lang=r.lang,
                group=group,
                topic=r.group,
                message=r.message,
                masked=r.text,
                order=r.order,
                cents=r.cents,
                gold=r.gold,
                item=items.find(r.order) if items else None,
                extra=group in EXTRA[number],
                variants={k: [d["action"], d["reason"]] for k, d in variants.items()},
                arms=[observed(r, d, host[a]) for a, d in actual.items()],
                checks=guard(r, host["safeguards"]),
            )
            if actual[e.LIVE[1]].get("span"):
                tagged, _ = slot_text(r.message, rows[key]["item"])
                rows[key]["tagged"] = folded(tagged)
            if key in races["cases"]:
                overlaps[key] = {}
                for mode, rec in races["cases"][key].items():
                    times = rec["ns"]
                    require(
                        times["start"] == 0 < times["committed"] < times["end"], "overlap timing"
                    )
                    overlaps[key][mode] = dict(
                        ns=times,
                        outcome=slim(rec["outcome"]),
                        retry=[slim(v) for v in rec["retry"]],
                        **flatten(rec["audit"], r),
                    )
        for arm in e.ARMS:
            check_counts([rows[r.key] for r in part], doc["groups"][group], arm)
    require(set(doc["cases"]) == set(rows) == set(previews) and len(overlaps) == 4, "coverage")
    for label in ("main", "external"):
        subset = [r for r in rows.values() if r["extra"] == (label == "external")]
        for arm in e.ARMS:
            check_counts(subset, doc[label], arm)
    for i, arm in enumerate(e.LIVE):
        flows = [
            f for r in rows.values() for name, f in r["arms"][i]["flows"].items() if name != "held"
        ]
        s = host[arm]["summary"]
        require(
            len(flows) == s["flows"]
            and sum(len(x["receipts"]) for x in flows) == s["receipts"]
            and sum(len(x["steps"]) for x in flows) == s["events"],
            "branch counts",
        )
    return dict(
        span=dict(
            natural={k: v["arms"] for k, v in doc["natural"].items()},
            cost=doc["cost"],
            short=doc["short"]["arms"],
            pairs=doc["matched"]["controls"],
            interval=doc["paired_natural"]["interval"],
            interruptions=doc["interruptions"],
        )
        if number == 13
        else None,
        rows=rows,
        overlaps=overlaps,
        live=e.LIVE,
        arms=e.ARMS,
        checks=doc["checks"],
        counts=[host[k]["summary"] for k in e.LIVE],
        states=host["safeguards"]["counts"],
        paired={k: v for k, v in doc["paired"].items() if k != "topics"},
        matched=doc["matched"]["all"] if "matched" in doc else None,
        main=doc["main"]["arms"],
        external=doc["external"]["arms"],
        groups={k: v["arms"] for k, v in doc["groups"].items()},
        languages={k: v["arms"] for k, v in doc["languages"].items()},
        ms=doc["latency"],
        cost=doc["calls_ms"],
        hashes={p.name: sha(p) for p in (e.LOCK, e.TRIAL, e.REPORT, e.HOST, e.RACE)},
    )


def payload():
    verify_files(offline=True)
    smoke = verify_live()
    previews = unpack(CHECK)
    require(previews["manifest"] == sha(MANIFEST), "preview archive")
    studies = {str(i): study(i, e, previews["rows"][str(i)]) for i, e in STUDIES.items()}
    return dict(
        studies=studies,
        smoke=smoke,
        totals=dict(
            messages=sum(len(d["rows"]) for d in studies.values()),
            decisions=sum(len(d["rows"]) * len(d["live"]) for d in studies.values()),
            flows=sum(s["flows"] for d in studies.values() for s in d["counts"]),
        ),
        binding=sha(MANIFEST),
        model=read(FROZEN)["build"]["gguf"],
        notices=[BITEXT, MASSIVE, (DATA / "bitext-LICENSE.txt").read_text(encoding="utf8")],
    )


def render(data):
    template = (VIEW / "compare.html").read_text(encoding="utf8")
    encoded = base64.b64encode(
        gzip.compress(safe_json(data).encode("utf8"), compresslevel=6, mtime=0)
    ).decode("ascii")
    for key, body in (
        ("CSS", (VIEW / "compare.css").read_text(encoding="utf8")),
        ("JS", (VIEW / "compare.js").read_text(encoding="utf8")),
        ("DATA", encoded),
    ):
        slot = "{{" + key + "}}"
        require(template.count(slot) == 1, "template")
        template = template.replace(slot, body)
    return template


def build(output):
    data = payload()
    html = render(data)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf8", newline="\n") as f:
        f.write(html)
    print(output.resolve(), len(html))
    for n, d in data["studies"].items():
        print(n, len(d["rows"]), d["counts"], len(d["overlaps"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=DEFAULT)
    build(p.parse_args().output)
