"""Paired, immutable baseline and contextual reads, plus diagnostics sharing those same reads."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts import refund_components_data as earlier
from scripts import refund_components_eval as study14
from scripts import refund_components_services as parts
from scripts import refund_token_data as last
from scripts import refund_token_eval as study15
from scripts import refund_token_services as tokens
from scripts.qwen_base import sha
from scripts.refund_cooperation_eval import one
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_sequence import SequenceAgent, previous
from scripts.refund_sequence_agreement import POLICY
from scripts.refund_sequence_fit import MODEL
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_history import HISTORY
from scripts.refund_token_preview import verify as verify_previous
from scripts.refund_token_replay import LOCAL, callbacks, original, stub
from scripts.refund_token_replay import NEW as OLD
from scripts.refund_transfer_check import unpack

NEW = "sixteenth"
LIVE = (OLD, NEW)
BASE = "fourteenth"
ARMS = (
    BASE,
    LOCAL,
    OLD,
    NEW,
    "host",
    "local",
    "forward_first",
    "bidirectional_first",
    "forward",
    "without_guard",
    "without_tokens",
    "without_witness",
    "absent",
)
LIMIT = 192 * 1024**2
REGRESSION = FOLDER / "regression.json.gz"


def body(d):
    return {k: v for k, v in d.items() if k not in ("ms", "vector")}


def decide(d, why):
    return dict(stub(d), action="review" if why else "ask", reason=why or "supported_defect")


def variants(d, absent=None):
    old = previous(d)
    first = original(old)
    arms = dict.fromkeys(ARMS, stub(d))
    arms.update({OLD: stub(old), BASE: stub(first), LOCAL: stub(first)})
    c = first.get("component")
    if c and not (c["match"]["hold"] or c.get("screen")):
        arms[LOCAL] = decide(first, None if c["scores"]["local"]["passed"] else "below_cut")
    if absent is not None:
        arms["absent"] = stub(absent)
    note = d.get("position", {})
    require(("prediction" in note) == ("contextual" in d), "unexpected contextual decision")
    if "contextual" in d:
        ctx = d["contextual"]
        original_pred = note["prediction"]
        arms["local"] = decide(d, original_pred["votes"]["local"])
        arms["host"] = decide(d, None)
        for mode, p in ctx["standalone"]["readouts"].items():
            arms[mode + "_first"] = decide(d, p["reason"])
        criteria = ctx["agreement"]["criteria"]
        arms["forward"] = decide(d, criteria["forward"]["reason"])
        for k in ("without_guard", "without_tokens", "without_witness"):
            arms[k] = decide(d, criteria["bidirectional"][k])
        require(
            decide(d, criteria["bidirectional"]["reason"]) == stub(d)
            and d["calls"] == 1
            and d["action"] in ("ask", "review")
            and old["action"] in ("ask", "review"),
            "scope drift",
        )
    return arms


def rerun(agent, row, record, n, *, same=True):
    require(agent.offline, "offline mode required")
    d = one(agent, row, n, *callbacks(row, record, n))
    require(d["reason"] != "model_failure", "bad replay " + row.key)
    if same:
        require(digest(body(record)) == digest(body(d)), "changed read " + row.key)
    return d


def alignment(old, d, key):
    require(
        digest(body(previous(d))) == digest(body(old))
        and old.get("vector") == d.get("vector")
        and (old["calls"], old["tokens"]) == (d["calls"], d["tokens"]),
        "unexpected upstream change " + key,
    )


def changes(rows, cases, a=OLD, b=NEW):
    return {
        name: [
            r.key
            for r in rows
            if r.gold == target
            and cases[r.key][yes]["action"] == "ask"
            and cases[r.key][no]["action"] != "ask"
        ]
        for name, target, yes, no in (
            ("gained", True, b, a),
            ("lost", True, a, b),
            ("fixed", False, a, b),
            ("added", False, b, a),
        )
    }


def stats(rows, cases, arms=ARMS):
    out = {}
    for name in arms:
        c = Counter((r.gold, cases[r.key][name]["action"]) for r in rows)
        require(
            all(a in ("propose", "review", "ask", "stop", "discard") for _, a in c),
            "unknown action",
        )
        out[name] = dict(
            n=len(rows),
            positive=sum(x.gold for x in rows),
            asked=c[True, "ask"],
            correct=c[True, "propose"],
            wrong=c[False, "propose"],
            mistakes=c[False, "ask"],
            missed=sum(c[True, a] for a in ("review", "stop", "discard")),
            calls=sum(cases[x.key][name]["calls"] for x in rows),
            tokens=sum(cases[x.key][name]["tokens"] for x in rows),
            stop=c[True, "stop"] + c[False, "stop"],
            discard=c[True, "discard"] + c[False, "discard"],
        )
    return out


def profile(rows, cases, arms=ARMS):
    return dict(
        all=stats(rows, cases, arms),
        languages={k: stats([r for r in rows if r.lang == k], cases, arms) for k in ("zh", "en")},
        changes=changes(rows, cases),
        errors={
            a: [
                r.key
                for r in rows
                if not r.gold and cases[r.key][a]["action"] in ("ask", "propose")
            ]
            for a in arms
        },
    )


def history(index):
    old = index == 14
    module = parts if old else tokens
    path = HISTORY if old else study15.TRIAL
    raw = unpack(path, LIMIT)
    bank = raw["records"] if old else raw["live"][OLD]
    lengths = read(study14.LOCK if old else study15.LOCK)["lengths"]
    rows = [r for part in (earlier if old else last).groups().values() for r in part]
    require(list(bank) == list(lengths) == [r.key for r in rows], "missing history")
    agent = SequenceAgent(
        Origin.CUSTOMER, catalog=module.catalog(), book=module.book(), offline=True
    )
    cases = {}
    detail = {}
    for r in rows:
        k = r.key
        rec = bank[k]
        d = rerun(agent, r, rec, lengths[k], same=False)
        alignment(rec, dict(d, **({"vector": rec["vector"]} if rec["calls"] else {})), k)
        if "contextual" in d:
            detail[k] = d["contextual"]
        cases[k] = {name: stub(x) for name, x in ((NEW, d), (OLD, rec))}
    result = profile(rows, cases, LIVE)
    print(
        index,
        result["all"],
        {k: (s[OLD]["asked"], s[NEW]["asked"]) for k, s in result["languages"].items()},
        result["errors"][NEW],
        flush=True,
    )
    return dict(source=sha(path), detail=detail, cases=cases, **result)


def check(path=REGRESSION, *, write=False):
    verify_previous(offline=True)
    doc = dict(
        policy=sha(POLICY),
        model=sha(MODEL),
        code={
            k: study_sha(ROOT / ("scripts/refund_sequence" + k + ".py"))
            for k in ("", "_model", "_agreement", "_fit", "_replay")
        },
        fourteen=history(14),
        fifteen=history(15),
    )
    if write:
        compress(path, doc)
    require(digest(doc) == digest(unpack(path)), "changed historical decisions")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=REGRESSION)
    a = p.parse_args()
    check(a.path, write=a.save)
