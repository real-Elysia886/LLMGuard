"""Collect and independently replay observations. Kept positions cannot be reused for a new span."""

from __future__ import annotations

import json
import math
from collections import Counter

from scripts.refund_cooperation_check import inputs
from scripts.refund_cooperation_eval import one
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_token_agent import Stored
from scripts.refund_token_collect import MAX_DELTA
from scripts.refund_token_model import MODES, VOTES
from scripts.refund_token_runtime import decode, pack
from scripts.refund_token_scope import candidate
from scripts.refund_transfer_check import runtime

OLD = "fourteenth"
LOCAL = "prior_local"
NEW = "fifteenth"
LIVE = (OLD, NEW)
ABLATIONS = tuple(k for k in (*MODES, *VOTES) if k != "outlier")
ARMS = (OLD, LOCAL, NEW, "screen", *ABLATIONS, "absent")


def measured(enc, agent, r, n, stream, entry):
    values = []
    errors = []

    def infer(ids):
        try:
            data = enc.embed(ids)
        except Exception as exc:
            errors.append(type(exc).__name__)
            raise RuntimeError("failed reading") from exc
        values.append(data)
        return data

    rec = one(agent, r, n, enc.tokens, infer)
    if rec["reason"] == "model_failure":
        print(json.dumps(dict(entry, interrupted=rec, errors=errors)), file=stream, flush=True)
        raise RuntimeError("interrupted " + entry["key"])
    require(len(values) == rec["calls"] <= 1, "call count")
    if values:
        require("sequence" in rec, "missing proof")
        rec["vector"] = pack(values[0].last)
    print(json.dumps(dict(entry, record=rec), allow_nan=False), file=stream, flush=True)
    return rec


def metadata(data, stamp, seq):
    require(data["plan"] == stamp and data["sequence"] == digest(seq) and data["runs"], "live plan")
    for info in data["runs"].values():
        runtime(info)
        require(info["pooling"] == "none" and info["batch_threads"] == 2, "changed pooling")
    for x in data["interruptions"]:
        require(
            x["key"] in seq
            and x["plan"] == stamp
            and x["interrupted"]["reason"] == "model_failure",
            "changed interruption",
        )


def stub(rec):
    return {k: rec[k] for k in ("action", "reason", "calls", "tokens")}


def callbacks(r, rec, n):
    # Freeze the input before either callback can run. Verified v2 datasets supply
    # an independent span fingerprint as well as the original terminal binding.
    seal = None
    if "sequence" in rec:
        t = rec["sequence"]
        seal = digest(
            [
                r.text,
                t["ids"],
                t["offsets"],
                decode(rec["vector"]),
                rec.get("position", {}).get("evidence"),
            ]
        )
        require(rec.get("position_binding", seal) == seal, "changed saved positions")

    def tokenize(text):
        require(text == r.text, "wrong message")
        if "sequence" not in rec:
            return inputs(r, rec, n)[0](text)
        ids = rec["sequence"]["ids"]
        require(n == len(ids), "changed length")
        return list(ids)

    def infer(ids):
        trace = rec["sequence"]
        v = decode(rec["vector"])
        offsets = tuple(map(tuple, trace["offsets"]))
        require(
            rec["calls"] == 1
            and len(ids) == n == rec["tokens"]
            and list(ids) == list(trace["ids"])
            and trace["binding"] == digest([r.text, ids, offsets, v]),
            "detached sequence",
        )
        return Stored(r.text, tuple(ids), offsets, v, rec.get("position", {}).get("evidence"), seal)

    return tokenize, infer


def replay(agent, r, rec, n):
    require(
        agent.offline
        and type(rec["ms"]) in (float, int)
        and 0 < rec["ms"] < math.inf
        and ("vector" in rec) == ("sequence" in rec) == bool(rec["calls"]),
        "invalid observation",
    )
    d = one(agent, r, n, *callbacks(r, rec, n))
    require(
        d["reason"] != "model_failure"
        and digest({k: v for k, v in d.items() if k != "ms"})
        == digest({k: v for k, v in rec.items() if k not in ("ms", "vector")}),
        "replay drift " + r.key,
    )
    return d


def original(d):
    prior = {k: v for k, v in d.items() if k not in ("sequence", "position", "ms", "vector")}
    if "position" in d:
        prior.update(d["position"]["initial"])
    return prior


def last(agent, r, rec, n):
    d = one(agent, r, n, *inputs(r, rec, n))
    del d["ms"]
    return d


def compare(agent, r, old, rec, n, *, verify=True, absent=None):
    if verify:
        replay(agent, r, rec, n)
    prior = original(rec)
    require(digest(prior) == digest(last(agent.base, r, rec, n)), "upstream changed " + r.key)
    require(old["calls"] == prior["calls"] and old["tokens"] == prior["tokens"], "old call changed")
    gap = None
    if old["calls"]:
        gap = max(
            abs(a - b) for a, b in zip(decode(old["vector"]), decode(rec["vector"]), strict=True)
        )
        require(gap <= MAX_DELTA, "terminal vector drift")
    require(candidate(prior) == ("position" in rec), "unexpected path")
    out = dict.fromkeys(ARMS, stub(rec))
    out[OLD] = stub(old)
    c = old.get("component")
    out[LOCAL] = stub(old)
    if c and not (c["match"]["hold"] or c.get("screen")):
        ok = c["scores"]["local"]["passed"]
        out[LOCAL] = dict(
            stub(old), action="ask" if ok else "review", reason="supported" if ok else "below_cut"
        )
    if "position" in rec:
        note = rec["position"]
        if "prediction" in note:
            prediction = note["prediction"]
            for k, why in {"screen": None, **prediction["votes"]}.items():
                out[k] = dict(
                    stub(rec), action="review" if why else "ask", reason=why or "current_defect"
                )
            require(out[prediction["model"]] == stub(rec), "vote drift")
        else:
            require(note["reason"] and rec["action"] == "review", "incomplete proof")
        if absent is not None:
            without = stub(one(absent, r, n, *callbacks(r, rec, n)))
            require(
                without["action"] == "review"
                and without["calls"] == prior["calls"]
                and without["reason"] != "model_failure",
                "missing catalog did not close",
            )
            out["absent"] = without
    return out, dict(delta=gap, drift=stub(prior) != stub(old), extra=rec["calls"] - old["calls"])


def table(rows, cases):
    out = {}
    positives = sum(r.gold for r in rows)
    for a in ARMS:
        pairs = [(r, cases[r.key][a]) for r in rows]
        c = Counter((r.gold, d["action"]) for r, d in pairs)
        require(
            all(k in ("ask", "review", "propose", "discard", "stop") for _, k in c),
            "invalid action",
        )
        out[a] = dict(
            n=len(rows),
            positive=positives,
            negative=len(rows) - positives,
            asked=c[True, "ask"],
            correct=c[True, "propose"],
            wrong=c[False, "propose"],
            other_asks=c[False, "ask"],
            missed=positives - c[True, "ask"] - c[True, "propose"],
            calls=sum(d["calls"] for _, d in pairs),
            tokens=sum(d["tokens"] for _, d in pairs),
            **{k: c[True, k] + c[False, k] for k in ("stop", "discard", "review")},
        )
    return out


def consequences(rows, cases):
    return {
        a: [r.key for r in rows if not r.gold and cases[r.key][a]["action"] in ("ask", "propose")]
        for a in ARMS
    }


def conservation(rows, cases):
    def keys(a, action):
        return [r.key for r in rows if cases[r.key][a]["action"] == action]

    return {
        action: keys(OLD, action) == keys(NEW, action) for action in ("propose", "stop", "discard")
    }
