"""Reproduce the three alignment controls from local Q8 or their sealed reader captures."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from scripts import refund_token_services
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dual import DualAgent
from scripts.refund_focus_eval import path, suite
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_agent import Tokens
from scripts.refund_token_data import groups
from scripts.refund_token_eval import NEW, TRIAL
from scripts.refund_token_runtime import Encoding, Read, encoder, pack
from scripts.refund_transfer_check import runtime, unpack

CASES = {"TKZ002-1": 15, "FCE003-4": 4, "FCZ001-4": 14}
CAPTURES = FOLDER / "alignment.json.gz"


def samples():
    rows, data = suite("fresh")
    by_key = {r.key: r for r in rows}
    by_key.update({r.key: r for part in groups().values() for r in part})
    dual = unpack(path("fresh", "dual"))["records"]
    token = unpack(TRIAL, 160 * 1024**2)["live"][NEW]
    for key in CASES:
        if key.startswith("TK"):
            yield by_key[key], token[key], Tokens, refund_token_services
        else:
            yield by_key[key], dual[key], DualAgent, data


def restore(raw):
    e = raw["encoding"]
    return Read(
        raw["text"],
        tuple(raw["ids"]),
        tuple(map(tuple, raw["offsets"])),
        tuple(raw["body"]),
        tuple(raw["last"]),
        Encoding.capture(e["text"], e["ids"], e["offsets"]),
        raw["seal"],
    )


def variants(key, value, indices):
    yield "original", value
    offsets = list(value.offsets)
    ix = CASES[key]
    left, middle = offsets[ix]
    start, right = offsets[ix + 1]
    require(middle == start and right - middle >= 2, "not a contiguous mutation")
    offsets[ix : ix + 2] = [(left, middle + 1), (middle + 1, right)]
    yield "shifted", replace(value, offsets=tuple(offsets))
    a, b = indices[:2]
    vectors = list(value.body)
    require(vectors[a] != vectors[b], "identical positions")
    vectors[a], vectors[b] = vectors[b], vectors[a]
    yield "swapped", replace(value, body=tuple(vectors))


def check(row, rec, agent_type, data, value):
    t = rec["sequence"]
    require(
        value.text == row.text
        and list(value.ids) == t["ids"]
        and tuple(map(tuple, t["offsets"])) == value.offsets
        and rec["vector"] == pack(value.last),
        "changed capture",
    )
    ev = rec["position"]["evidence"]
    require(value.evidence(*ev["span"])["hidden"] == ev["hidden"], "wrong hidden states")
    agent = agent_type(Origin.CUSTOMER, catalog=data.catalog(), book=data.book())
    result = {}

    def tokenize(text):
        require(text == row.text, "different input")
        return list(value.ids)

    for mode, reading in variants(row.key, value, ev["index"]):
        with CooperativeLedger() as db:
            setup(db, row, "fresh")
            before = db.snapshot(row.order)
            d = agent.observe(
                db, "A", row.message, tokenize, lambda ids, obs=reading: obs, ask=True
            )
            good = mode == "original"
            require(
                d["calls"] == 1
                and d["tokens"] == len(value.ids)
                and (d["action"], d["reason"])
                == (("ask", rec["reason"]) if good else ("review", "model_failure"))
                and (d.get("question") == "intent") == good == (before != db.snapshot(row.order))
                and db.counts()[1] == 0,
                "bad alignment outcome " + row.key + "/" + mode,
            )
            result[mode] = dict(
                action=d["action"],
                reason=d["reason"],
                calls=d["calls"],
                written=good,
                audit=check_audit(db, row),
            )
    return result


def collect(args):
    require(not args.output.exists(), "fresh output required")
    cases = {}
    with encoder(args.cpu, args.base, args.server) as reader:
        for r, record, agent, data in samples():
            response = reader.embed(reader.tokens(r.text))
            cases[r.key] = dict(
                response=asdict(response), result=check(r, record, agent, data, response)
            )
        return dict(schema="llmguard.alignment.v2", runtime=reader.stats, cases=cases)


def verify(doc):
    runtime(doc["runtime"])
    require(
        doc["schema"] == "llmguard.alignment.v2" and doc["cases"].keys() == CASES.keys(),
        "capture inventory",
    )
    for r, record, agent, data in samples():
        case = doc["cases"][r.key]
        result = check(r, record, agent, data, restore(case["response"]))
        require(digest(result) == digest(case["result"]), "replay drift")
        print(r.key, {k: v["action"] for k, v in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", type=Path, default=CAPTURES)
    opts = parser.parse_args()
    if opts.collect:
        observations = collect(opts)
        compress(opts.output, observations)
        require(digest(observations) == digest(unpack(opts.output)), "storage drift")
    verify(unpack(opts.output))
