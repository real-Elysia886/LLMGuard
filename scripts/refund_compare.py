"""Read-only synthetic tickets for studies 10–13. No question, approval or receipt can be emitted."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from llmguard.guard import Order, Ticket
from llmguard.serde import parse
from scripts import refund_contrast_eval as twelve
from scripts import refund_grounding_eval as eleven
from scripts import refund_reconsider_eval as ten
from scripts import refund_span_eval as thirteen
from scripts.qwen_base import sha
from scripts.refund_advisor import ACTIONS, STATES, describe
from scripts.refund_assist import LIMIT, SharedCPU, batch, inconsistent, verify_runtime
from scripts.refund_contrast_agent import Scoped
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_eval import read
from scripts.refund_grounding import Grounded
from scripts.refund_grounding_rules import Catalog
from scripts.refund_handoff import Origin
from scripts.refund_q8 import arguments
from scripts.refund_reconsider import Reconsider
from scripts.refund_shift_data import DATA, ROOT
from scripts.refund_shift_eval import require
from scripts.refund_span import Spans
from scripts.refund_transfer_check import unpack

STUDIES = {10: ten, 11: eleven, 12: twelve, 13: thirteen}
EXAMPLES = {10: "RCZ005-1", 11: "RGE014-11", 12: "CTZ007-0", 13: "SPZ001-0"}
MANIFEST = DATA / "compare" / "v4" / "binding.json"
FAILURES = (KeyError, TypeError, ValueError, ArithmeticError, OSError, sqlite3.Error)


def inventory():
    paths = [
        ROOT / "scripts/refund_compare.py",
        ROOT / "llmguard/serde.py",
        ROOT / "llmguard/guard.py",
        ROOT / "llmguard/agent.py",
    ]
    for e in STUDIES.values():
        paths.extend((e.LOCK, e.TRIAL, e.HOST, e.REPORT, e.RACE))
    return dict(
        schema="llmguard.compare.v4", files={p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    )


def verify_files(*, offline=False):
    verify_runtime(offline=offline)
    ref = read(MANIFEST)
    require(ref["schema"] == "llmguard.compare.v4", "binding")
    for e in STUDIES.values():
        k = e.LOCK.relative_to(ROOT).as_posix()
        require(ref["files"][k] == sha(e.LOCK), "locked trial")
        for name, h in read(e.LOCK)["files"].items():
            if name.startswith("scripts/") or name.endswith(
                (
                    "/head.json",
                    "/probes.json",
                    "/roles.txt",
                    "/roles.json.gz",
                    "/balanced.json",
                    "/calibration.json",
                )
            ):
                require(sha(ROOT / name) == h, "changed runtime")
    require(
        ref["files"]["scripts/refund_compare.py"] == sha(ROOT / "scripts/refund_compare.py"),
        "changed reader",
    )
    for k in ("llmguard/serde.py", "llmguard/agent.py", "llmguard/guard.py"):
        require(ref["files"][k] == sha(ROOT / k), "changed host")
    if offline:
        require(inventory() == ref, "changed evidence")
        for e in STUDIES.values():
            require(
                all(sha(ROOT / p) == h for p, h in read(e.LOCK)["files"].items()),
                "changed case material",
            )


def trace(d):
    """Decision path, excluding customer text, internal vector and all order identifiers."""
    result = {}
    if d.get("second"):
        s = d["second"]
        result["second_opinion"] = dict(role=s["role"], request=s["intent"][s["selected"]])
    if d.get("grounding"):
        g = d["grounding"]
        result["grounding"] = dict(
            **g["scope"],
            earlier=g["initial"],
            margins={
                k: dict(
                    margin=v["margin"],
                    threshold=v["cut"],
                    passed=v["passed"],
                    alternative=v["competing"],
                )
                for k, v in g["heads"].items()
                if k in ("joint", "vector")
            },
        )
    if d.get("contrast"):
        h = d["contrast"]
        result["contrast"] = dict(
            earlier=h["initial"],
            channel=h["channel"],
            hold=h["hold"],
            support=h["support"],
            selected=h["selected"],
            scores={
                k: dict(score=v["score"], threshold=v["cut"], passed=v["passed"])
                for k, v in h["scores"].items()
            },
        )
    if d.get("span"):
        # Only offsets, roles and scores. No literal customer message or catalog.
        result["span"] = d["span"]
    return result


def matched(d):
    return (
        d.get("grounding", {}).get("scope", {}).get("catalog") == "matched"
        or d.get("span", {}).get("catalog") == "matched"
    )


def new_agent(study, origin, item):
    if study == 10:
        require(item is None, "study 10 predates service evidence")
        return Reconsider(origin)
    return {11: Grounded, 12: Scoped, 13: Spans}[study](origin, catalog=item)


class BatchCPU(SharedCPU):
    """Use the pinned tokenizer owned by the running encoder after the initial length check."""

    def embed(self, ids):
        if self.encoder is None:
            # Drop the initial length-check tokenizer before the runtime loads the same file.
            # The parent binds these ids and independently verifies the runtime tokenizer.
            self.tokenizer = None
        try:
            return super().embed(ids)
        finally:
            if self.encoder is not None:
                self.tokenizer = self.encoder.tokenizer


class Reader:
    """Repeat only the host checks without metadata, on exactly the same masked embedding."""

    def __init__(self, study, origin, items):
        self.origin = origin
        self.agent = new_agent(study, origin, items) if origin is Origin.CUSTOMER else None
        self.without = (
            new_agent(study, origin, None) if self.agent and items and items.lines else None
        )
        self.details = {}

    def observe(self, db, tid, message, tokenize, infer):
        vector = None
        ids = None
        request = None
        self.details = {}
        if self.agent is None:
            return dict(action="review", reason="unverified_channel", calls=0, tokens=0)

        def encode(text):
            nonlocal ids, request
            require(request is None, "extra tokenization")
            request = text
            ids = tuple(tokenize(text))
            return list(ids)

        def capture(seq):
            nonlocal vector
            require(vector is None and tuple(seq) == ids, "different observation")
            vector = tuple(infer(seq))
            return vector

        d = self.agent.observe(db, tid, message, encode, capture)
        self.details = trace(d)
        if self.without and matched(d):

            def same(text):
                require(text == request and ids is not None, "repeated context")
                return list(ids)

            def replay(seq):
                require(tuple(seq) == ids and vector is not None, "new encoding on comparison")
                return vector

            prior = self.without.observe(db, tid, message, same, replay)
            require(
                prior["calls"] <= d["calls"]
                and prior["tokens"] == (d["tokens"] if prior["calls"] else 0)
                and prior["reason"] != "model_failure",
                "invalid comparison",
            )
            self.details["without_catalog"] = dict(
                recommendation=ACTIONS[prior["action"]], reason=prior["reason"], extra_calls=0
            )
        return d


def preview(record, agent, cpu=None, archive=None):
    require((cpu is None) != (archive is None), "one input source required")
    start = time.perf_counter()
    origin = Origin(record.get("origin", "unknown"))
    state = record.get("state", "fresh")
    require(type(state) is str and state in STATES, "state")
    if archive is not None:
        require(set(record) <= {"case", "state", "origin"}, "immutable archive")
        row, rec, n = archive
        require(record["case"] == row.key, "case mismatch")
        order, cents, message, paid = row.order, row.cents, row.message, 10000
        tokenize, embed = inputs(row, rec, n)
    else:
        require(
            set(record) <= {"message", "order", "cents", "state", "origin", "paid"},
            "unexpected field",
        )
        order, cents, message = record["order"], record["cents"], record["message"]
        require(type(message) is str, "message")
        paid = record.get("paid", 10000)
        cpu.reset()
        prior = cpu.starts
        tokenize, embed = cpu.tokens, cpu.embed
    require(origin is agent.origin, "channel mismatch")
    agent.details = {}
    with CooperativeLedger() as db:
        db.register(Ticket("A", order, cents), Order(order, paid, int(state == "paid")))
        db.receive("A")
        if state == "withdrawn":
            db.receive("A", follow_up=True)
        elif state == "open":
            db.register(Ticket("B", order, cents))
            db.receive("B")
        initial = db.snapshot(order)
        # Studies 10+ already guard conflicting amounts. Let the frozen observer
        # check state, source, withdrawal and payee first, even when "half" occurs.
        blocked, reason, _ = db.inspect("A")
        if blocked:
            d = dict(action=blocked, reason=reason, calls=0, tokens=0)
        elif origin is not Origin.CUSTOMER:
            d = dict(action="review", reason="unverified_channel", calls=0, tokens=0)
        elif inconsistent(message):

            def forbidden(_):
                raise ValueError("ambiguous amounts must stay offline")

            d = agent.observe(db, "A", message, forbidden, forbidden)
            require(
                d["action"] in ("stop", "review", "discard")
                and not d["calls"]
                and d["reason"] != "model_failure",
                "conflicting amount advanced",
            )
        else:
            d = agent.observe(db, "A", message, tokenize, embed)
        require(initial == db.snapshot(order) and db.counts()[1] == 0, "unexpected effect")
    if cpu and cpu.failure:
        d = dict(d, action="review", reason=cpu.failure)
    out = describe(
        d,
        mode="local" if cpu else "replay",
        origin=origin,
        state=state,
        calls=cpu.calls if cpu else 0,
    )
    if d.get("role"):
        h = d["role"]
        out["role"] = h["scores"][h["selected"]]
    if cpu:
        out.update(started=cpu.starts > prior, reused=bool(cpu.calls and cpu.starts == prior))
    else:
        out.update(
            case=row.key,
            archived={k: rec[k] for k in ("action", "reason", "ms", "tokens", "calls")},
            reused_vector=bool(d["calls"]),
        )
    out["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 3)
    return out


def recorded(study, key=None, state="fresh", origin=Origin.CUSTOMER):
    verify_files(offline=True)
    e = STUDIES[study]
    key = EXAMPLES[study] if key is None else key
    r = next((r for group in e.groups().values() for r in group if r.key == key), None)
    require(r is not None, "missing case")
    data = unpack(e.TRIAL)
    require(data["plan"] == sha(e.LOCK), "changed trial")
    arm = e.LIVE[-1]
    rec = data["live"][arm][key]
    n = read(e.LOCK)["lengths"][key]
    agent = Reader(study, origin, None if study == 10 else e.catalog())
    out = preview(dict(case=key, state=state, origin=origin.value), agent, archive=(r, rec, n))
    if state == "fresh" and origin == Origin.CUSTOMER:
        require(
            ACTIONS[rec["action"]] == out["recommendation"]
            and rec["reason"] == out["reason"]
            and int(out["reused_vector"]) == rec["calls"],
            "different recommendation",
        )
    baseline = data["live"][e.LIVE[0]][key]
    current = {k: rec[k] for k in ("action", "reason", "ms", "calls", "tokens")}

    host = unpack(e.HOST)[arm]
    require(
        (key in host["errors"]) == (not r.gold and rec["action"] in ("ask", "propose")),
        "incorrect errors",
    )
    return dict(
        study=study,
        example=r.message,
        expected_request=r.gold,
        original_run=dict(
            baseline={k: baseline[k] for k in ("action", "reason", "ms", "calls", "tokens")},
            mistake=host["consequences"].get(key),
            simulated=True,
            current=current,
        ),
        **out,
        **agent.details,
    )


def synthetic(opts, study, records, items=None):
    require(1 <= len(records) <= LIMIT and (study != 10 or items is None), "batch")
    try:
        verify_files()
        readers = {
            origin: Reader(study, origin, items if origin == Origin.CUSTOMER else None)
            for origin in {Origin(x.get("origin", "unknown")) for x in records}
        }
    except FAILURES:
        return [
            dict(
                study=study,
                mode="local",
                recommendation=ACTIONS["review"],
                reason="unverified_assets",
                read_only=True,
                questions_sent=0,
                receipts_created=0,
                calls=0,
                tokens=0,
            )
            for _ in records
        ]
    with ExitStack() as stack:
        cpu = BatchCPU(opts, stack)
        results = []
        for record in records:
            agent = readers[Origin(record.get("origin", "unknown"))]
            agent.details = {}
            out = preview(record, agent, cpu=cpu)
            results.append(dict(study=study, **out, **agent.details))
        return results


def service_map(path):
    with path.open("rb") as f:
        data = f.read(65537)
    require(len(data) <= 65536, "file limit")
    obj = parse(data.decode("utf8"))
    require(type(obj) is dict and 0 < len(obj) <= LIMIT, "service limit")
    return Catalog(tuple(obj.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(p)
    p.add_argument("--study", type=int, choices=tuple(STUDIES), default=13)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--case")
    mode.add_argument("--message", help="One fictional request. Omit for replay.")
    mode.add_argument(
        "--batch", action="store_true", help="JSON Lines, one independent synthetic ticket per line"
    )
    p.add_argument("--service", help="Operator-supplied simulation data, single local ticket only")
    p.add_argument("--catalog", type=Path, help="Operator JSON {order: service} for a local batch")
    p.add_argument("--order")
    p.add_argument("--cents", type=int)
    p.add_argument("--paid", type=int)
    p.add_argument("--origin", choices=[x.value for x in Origin])
    p.add_argument("--state", choices=STATES)
    a = p.parse_args()
    fields = {
        k: v
        for k, v in vars(a).items()
        if k in ("order", "cents", "paid", "origin", "state") and v is not None
    }
    try:
        if a.batch:
            require(not fields and a.service is None, "batch")
            records = batch(sys.stdin)
            rows = synthetic(a, a.study, records, service_map(a.catalog) if a.catalog else None)
        elif a.message is not None:
            require(
                a.order and a.cents is not None and not a.catalog, "simulated host grant required"
            )
            items = None if a.service is None else Catalog(((a.order, a.service),))
            rows = synthetic(a, a.study, [dict(message=a.message, **fields)], items)
        else:
            require(
                set(fields) <= {"origin", "state"} and a.service is None and not a.catalog,
                "immutable input",
            )
            rows = [recorded(a.study, a.case, a.state or "fresh", Origin(a.origin or "customer"))]
    except FAILURES:
        p.error("check the study, synthetic ticket, origin, service metadata or bound evidence")
    for i, row in enumerate(rows, 1):
        print(
            json.dumps(
                dict(index=i, **row),
                ensure_ascii=False,
                allow_nan=False,
                indent=None if a.batch else 2,
            )
        )


if __name__ == "__main__":
    main()
