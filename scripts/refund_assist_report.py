"""Portable, network-free walkthrough of the recorded interface between the model and host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmguard.audit import verify_audit
from scripts import refund_alignment_data as third
from scripts import refund_cooperation_data as fifth
from scripts import refund_dialogue_data as sixth
from scripts import refund_handoff_data as seventh
from scripts import refund_history_data as fourth
from scripts import refund_resolver_eval as ninth
from scripts import refund_shift_data as first
from scripts import refund_speaker_eval as eighth
from scripts import refund_transfer_testset as second
from scripts.qwen_base import sha
from scripts.refund_assist_check import CHECK
from scripts.refund_audit import INDEX, ROUNDS, check_index
from scripts.refund_deploy import FROZEN
from scripts.refund_dialogue_host import FORM, REVIEW
from scripts.refund_eval import read
from scripts.refund_handoff_check import slim
from scripts.refund_shift_data import DATA, ROOT
from scripts.refund_shift_eval import require
from scripts.refund_shift_host import FLOWS
from scripts.refund_transfer_check import unpack

VIEW = ROOT / "scripts/viewer"
DEFAULT = Path("output/LLMGuard-Assist.html")


def flatten(audit, r):
    """Preserve every event in ledger order, including repeated and refused events."""
    require(
        verify_audit(audit) == audit and audit["opening"]["order_id"] == r.order, "incorrect audit"
    )
    seq = []
    # Sequence numbers are database-wide. A different order can consume one.
    for e in audit["events"]:
        a = e["action"]
        seq.append(
            [
                e["ticket"],
                a.get("host") or a["tool"],
                e["verdict"],
                e["reason"],
                e["before_cents"],
                e["after_cents"],
                e["revision"],
                e["seq"],
            ]
        )
    return dict(
        steps=seq,
        receipts=audit["receipts"],
        left=audit["remaining_cents"],
        grants=[(g["ticket_id"], g["authorized_cents"]) for g in audit["grants"]],
    )


def trials(r, d, host):
    entries = host["items"].get(r.key)
    has_flow = d["action"] in ("ask", "propose")
    require(bool(entries) == has_flow, "missing workflow")
    if not has_flow:
        if "held" not in host:
            return {}
        return dict(held=flatten(host["held"][r.key], r))
    expect = REVIEW + FORM if d["action"] == "ask" else REVIEW
    require(tuple(x["case"] for x in entries) == expect, "missing scenario")
    return {
        t["case"]: dict(reply=t["reply"], statuses=t["statuses"], **flatten(t["audit"], r))
        for t in entries
    }


def compact(d):
    result = dict(**slim(d), ms=d["ms"])
    if d.get("joint"):
        result["intent"] = d["joint"][d["selected"]]
    if d.get("role"):
        h = d["role"]
        result["role"] = h["scores"][h["selected"]]
    if d.get("speaker"):
        h = d["speaker"]
        m = h["selected"]
        result["speaker"] = dict(score=h["scores"][m], cut=h["cuts"][m], passed=h["accepted"][m])
    if d.get("score"):
        result["semantic"] = d["score"].get("transfer") or d["score"]["open"]
        result["binary"] = d["score"]["binary"]
    if d.get("support"):
        result["support"] = d["support"][d["selected"]]
    return result


def early(cases, totals, index):
    """Namespace repeated messages by round, preserving the original case and order IDs."""
    for n, groups in enumerate((first.evaluation, second.groups, third.cohorts, fourth.groups), 1):
        name = ROUNDS[n - 1]
        rows = unpack(DATA / f"refund-{name}-live.json.gz")["records"]
        items = unpack(DATA / f"refund-{name}-host.json.gz")["items"]
        seen, count = set(), 0
        for family, part in groups().items():
            for r in part:
                k = r.key
                require(k not in seen, "duplicate case")
                seen.add(k)
                d = rows[k]
                variants = {a: b["action"] for a, b in d.get("arms", {}).items()}
                require(
                    variants.get("guarded", "discard") == d["action"],
                    "incorrect baseline",
                )
                result = compact(d)
                item = items.get(k, [])
                row = dict(
                    round=n,
                    original=k,
                    group=family,
                    lang=r.lang,
                    kind=r.kind,
                    message=r.message,
                    order=r.order,
                    cents=r.cents,
                    masked=r.text,
                    topic=r.group,
                    result=result,
                    variants=variants,
                )
                if n == 4:
                    states = item["states"]
                    require(tuple(states) == fourth.STATES, "history state coverage")
                    fresh = states["fresh"]["decision"]
                    require(fresh["baseline"] == d["action"], "history baseline")
                    row["old"] = slim(d)
                    result.update(slim(fresh), status_score=fresh["status_score"])
                    row["variants"] = {"guarded": d["action"], "combined": result["action"]}
                    row["states"] = {
                        m: dict(**slim(v["decision"]), audit=flatten(v["audit"], r))
                        for m, v in states.items()
                    }
                    item = item["flows"]
                expect = ("open", "paid", "reject", "revoke", "approve") if n == 4 else FLOWS
                require(
                    tuple(x["case"] for x in item) == (expect if result["action"] == "ask" else ()),
                    "incomplete form history",
                )
                count += len(item)
                row["flows"] = {
                    x["case"]: dict(statuses=x["statuses"], **flatten(x["audit"], r)) for x in item
                }
                cases[f"{n}-{k}"] = row
        require(seen == set(rows) and len(rows) == index["studies"][name]["inputs"], "coverage")
        totals[n] = dict(flows=count)


def evidence(index):
    # Fifth and sixth share an archive. The ninth includes a second independent
    # run of the eighth policy on the *same* messages, including its mistakes.
    paired = unpack(sixth.HOST)
    last = unpack(ninth.HOST)
    assist = read(CHECK)
    cases = {}
    totals = {}
    early(cases, totals, index)
    docs = {}
    for n, (module, host) in enumerate(
        (
            (fifth, paired["fifth"]),
            (sixth, paired["joint"]),
            (seventh, unpack(seventh.HOST)),
            (eighth, unpack(eighth.HOST)),
            (ninth, last["ninth"]),
        ),
        5,
    ):
        data = unpack(module.TRIAL)
        report = read(module.REPORT)
        docs[n] = report
        active = data.get("records") or data["live"]["customer" if n == 7 else "ninth"]
        require(
            sha(module.TRIAL) == host["source"] and sha(module.LOCK) == data["plan"], "host binding"
        )
        seen = set()
        for family, part in module.groups().items():
            for r in part:
                k = r.key
                require(k not in cases, "reused case ID")
                d = active[k]
                if n == 9:
                    variants = report["cases"][k]
                    old = data["live"]["eighth"][k]
                elif n == 8:
                    variants = report["cases"][k]["arms"]
                    old = None
                elif n == 7:
                    variants = report["fresh"]["cases"][k]
                    old = data["live"]["joint"][k]
                else:
                    variants = d["arms"]
                    old = None
                require(
                    variants["customer" if n == 7 else "both"]["action"] == d["action"],
                    "selected variant",
                )
                row = dict(
                    round=n,
                    group=family,
                    lang=r.lang,
                    kind=r.kind,
                    message=r.message,
                    order=r.order,
                    cents=r.cents,
                    masked=r.text,
                    topic=r.group,
                    result=compact(d),
                    variants={a: b["action"] for a, b in variants.items()},
                    flows=trials(r, d, host),
                )
                if old is not None:
                    row["old"] = compact(old)
                if n == 9:
                    row["previous"] = trials(r, old, last["eighth"])
                    if k in assist["halves"]:
                        row["half"] = assist["halves"][k]["cents"]
                cases[k] = row
                seen.add(k)
        require(
            seen == set(active) and len(seen) == index["studies"][ROUNDS[n - 1]]["inputs"],
            "case coverage",
        )
        totals[n] = host["summary"]
    totals["baseline"] = last["eighth"]["summary"]
    return cases, totals, docs[9]


def races(cases):
    records = read(ninth.RACE)["cases"]
    result = {}
    for key, rows in records.items():
        r = next(x for group in ninth.groups().values() for x in group if x.key == key)
        result[key] = {}
        for mode, item in rows.items():
            d = item["outcome"]
            t = item["ns"]
            require(
                t["start"] == 0 < t["committed"] < t["end"]
                and d["action"]
                == (cases[key]["result"]["action"] if mode == "unrelated" else "discard"),
                "overlap",
            )
            result[key][mode] = dict(
                ns=t,
                decision=slim(d),
                retry=[slim(v) for v in item["retry"]],
                audit=flatten(item["audit"], r),
            )
    return result


def payload():
    index = check_index()
    cases, totals, doc = evidence(index)
    return dict(
        cases=cases,
        totals=totals,
        races=races(cases),
        studies=index["studies"],
        overlaps=index["overlaps"],
        previews=index["previews"],
        provenance=dict(
            archive=sha(ninth.TRIAL),
            model=read(FROZEN)["build"]["gguf"],
            report=sha(ninth.REPORT),
            index=sha(INDEX),
            plan=sha(ninth.LOCK),
        ),
        cutoff=read(ninth.MODEL)["board"][doc["selected"]]["cuts"],
        paired=doc["paired"],
        latency=doc["latency"],
        inference=doc["calls_ms"],
        arms=doc["overall"]["arms"],
        groups={k: v["arms"] for k, v in doc["groups"].items()},
        license=(DATA / "bitext-LICENSE.txt").read_text(encoding="utf8"),
        clinc=(DATA / "clinc-LICENSE.txt").read_text(encoding="utf8"),
    )


def safe_json(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def render(data):
    template = (VIEW / "assist.html").read_text(encoding="utf8")
    for key, body in (
        ("CSS", (VIEW / "assist.css").read_text(encoding="utf8")),
        ("JS", (VIEW / "assist.js").read_text(encoding="utf8")),
        ("DATA", safe_json(data)),
    ):
        placeholder = f"{{{{{key}}}}}"
        require(template.count(placeholder) == 1, "template mismatch")
        template = template.replace(placeholder, body)
    return template


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=DEFAULT)
    a = p.parse_args()
    data = payload()
    html = render(data)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(html)
    print(
        a.output.resolve(),
        len(data["cases"]),
        "messages",
        sum(t["flows"] for t in data["totals"].values()),
        "branches",
    )


if __name__ == "__main__":
    main()
