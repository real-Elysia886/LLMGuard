"""One read-only Agent decision for a fictional study ticket. Never send a form or create a receipt."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from scripts.refund_advisor import ACTIONS, STATES
from scripts.refund_assist import LIMIT, batch
from scripts.refund_compare import FAILURES, preview
from scripts.refund_components_book import Book
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha as sha
from scripts.refund_q8 import arguments
from scripts.refund_sequence import SequenceAgent
from scripts.refund_sequence_agreement import CEILING, MINIMUM, PEAK
from scripts.refund_sequence_data import groups
from scripts.refund_sequence_eval import FOLDER, HOST, LOCK, RACE, REPORT, TRIAL, files
from scripts.refund_sequence_replay import LIMIT as MAX_BYTES
from scripts.refund_sequence_replay import NEW, OLD
from scripts.refund_sequence_services import book, catalog
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import require
from scripts.refund_token_preview import CONFIGS, CPU, position
from scripts.refund_token_preview import verify as earlier
from scripts.refund_token_replay import callbacks, stub
from scripts.refund_transfer_check import unpack

EXAMPLE = "SQZ019-0"
BINDING = FOLDER / "binding.json"


def inventory():
    paths = (
        LOCK,
        TRIAL,
        REPORT,
        HOST,
        RACE,
        Path(__file__).resolve(),
        *(ROOT / f"scripts/refund_sequence_{k}.py" for k in ("race", "host", "check")),
        *(
            ROOT / f"scripts/refund_{k}.py"
            for k in (
                "dialogue_race",
                "dialogue_host",
                "handoff_host",
                "casework",
                "compare",
                "assist",
                "advisor",
            )
        ),
    )
    return dict(
        schema="llmguard.sequence.preview.v1",
        files={p.resolve().relative_to(ROOT.resolve()).as_posix(): sha(p) for p in paths},
    )


def verify(*, offline=False):
    earlier(offline=offline)
    ref = read(BINDING)
    require(
        ref["schema"] == "llmguard.sequence.preview.v1" and read(LOCK)["files"] == files(),
        "reader changed",
    )
    if offline:
        require(ref == inventory(), "study evidence changed")
    else:
        for path in (
            LOCK,
            Path(__file__).resolve(),
            ROOT / "scripts/refund_compare.py",
            ROOT / "scripts/refund_assist.py",
        ):
            require(
                ref["files"][path.resolve().relative_to(ROOT.resolve()).as_posix()] == sha(path),
                "changed reader",
            )


def context(ctx):
    agreement = ctx["agreement"]
    modes = {}
    for k, v in ctx["standalone"]["readouts"].items():
        policy = agreement["criteria"][k]
        modes[k] = dict(
            score=v["score"],
            minimum=MINIMUM,
            peak=max(v["tags"]),
            ceiling=CEILING,
            peak_span=v["peak_span"],
            state_cut=policy["cut"],
            reason=policy["reason"],
            without_tokens=policy["without_tokens"],
            without_witness=policy["without_witness"],
        )
    return dict(
        selected=ctx["standalone"]["model"],
        state=agreement["state"],
        original_peak=agreement["previous_peak"],
        original_ceiling=PEAK,
        guard=agreement["guard"],
        readouts=modes,
        reason=agreement["reason"],
    )


class Reader:
    def __init__(self, origin, mode, archive=None):
        require(mode in CONFIGS and type(origin) is Origin, "unregistered configuration")
        self.origin = origin
        self.archive = archive
        self.agent = SequenceAgent(
            origin,
            catalog=catalog(),
            book=book() if mode == "ready" else Book(),
            offline=archive is not None,
        )
        self.details = {}

    def observe(self, db, tid, message, tokenize, infer):
        if self.archive is not None:
            r, d, n = self.archive
            ticket = db.state(tid).ticket
            require(
                message == r.message
                and (r.order, r.cents) == (ticket.order_id, ticket.authorized_cents),
                "wrong case",
            )
            tokenize, infer = callbacks(r, d, n)
        d = self.agent.observe(db, tid, message, tokenize, infer)
        if "position" in d:
            self.details["predicate"] = position(d["position"])
        if "contextual" in d:
            self.details["context"] = context(d["contextual"])
        return d


def original(key=EXAMPLE, state="fresh", origin=Origin.CUSTOMER, mode="ready"):
    verify(offline=True)
    plan = read(LOCK)
    require(key in plan["lengths"], "unknown case")
    live = unpack(TRIAL, MAX_BYTES)["live"]
    r = next(r for part in groups().values() for r in part if r.key == key)
    d = live[NEW][key]
    data = r, d, plan["lengths"][key]
    reader = Reader(origin, mode, data)
    out = preview(dict(case=key, origin=origin.value, state=state), reader, archive=data)
    report = unpack(REPORT, MAX_BYTES)
    if state == "fresh" and origin is Origin.CUSTOMER:
        expect = report["cases"][key][NEW if mode == "ready" else "absent"]
        require(
            (out["recommendation"], out["reason"], int(out["reused_vector"]))
            == (ACTIONS[expect["action"]], expect["reason"], expect["calls"]),
            "decision changed",
        )
        if "contextual" in d and mode == "ready":
            require(
                digest(reader.details["context"]) == digest(context(d["contextual"])),
                "changed support",
            )
    consequence = None
    if not r.gold and d["action"] in ("ask", "propose"):
        consequence = unpack(HOST, MAX_BYTES)[NEW]["consequences"][key]
    return dict(
        study=16,
        inventory=mode,
        example=r.message,
        masked=r.text,
        eligible=r.gold,
        previous=dict(**stub(live[OLD][key]), ms=live[OLD][key]["ms"]),
        inserted=next(
            (
                v["details"][key]["prior"]["mark"]
                for v in report["localization"].values()
                if key in v["details"]
            ),
            None,
        ),
        original_simulated_consequence=consequence,
        **out,
        **reader.details,
    )


def synthetic(opts, records, mode="ready"):
    require(1 <= len(records) <= LIMIT and mode in CONFIGS, "batch size")
    titles = catalog()
    require(all(titles.find(r["order"]) for r in records), "study orders only")
    origins = {Origin(r.get("origin", "unknown")) for r in records}
    try:
        verify()
        readers = {o: Reader(o, mode) for o in origins}
    except FAILURES:
        return [
            dict(
                study=16,
                mode="local",
                inventory=mode,
                recommendation="manual_review",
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
        cpu = CPU(opts, stack)
        result = []
        for r in records:
            reader = readers[Origin(r.get("origin", "unknown"))]
            out = preview(r, reader, cpu=cpu)
            result.append(dict(study=16, inventory=mode, **out, **reader.details))
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--case")
    group.add_argument("--message", help="Fictional request for a study order")
    group.add_argument(
        "--batch", action="store_true", help="One independent synthetic ticket per JSON line"
    )
    p.add_argument("--inventory", choices=CONFIGS, default="ready")
    p.add_argument("--order")
    p.add_argument("--cents", type=int)
    p.add_argument("--paid", type=int)
    p.add_argument("--state", choices=STATES)
    p.add_argument("--origin", choices=[o.value for o in Origin])
    a = p.parse_args()
    fields = {
        k: v
        for k, v in vars(a).items()
        if k in ("order", "cents", "paid", "origin", "state") and v is not None
    }
    try:
        if a.batch:
            require(not fields, "conflicting flags")
            result = synthetic(a, batch(sys.stdin), a.inventory)
        elif a.message is not None:
            require(a.order and a.cents is not None, "synthetic ticket required")
            result = synthetic(a, [dict(message=a.message, **fields)], a.inventory)
        else:
            require(set(fields) <= {"origin", "state"}, "immutable archive")
            result = [
                original(
                    a.case or EXAMPLE,
                    a.state or "fresh",
                    Origin(a.origin or "customer"),
                    a.inventory,
                )
            ]
    except FAILURES:
        p.error("check the frozen evidence, fictional order, state, origin and limits")
    for i, out in enumerate(result, 1):
        print(
            json.dumps(
                dict(index=i, **out),
                ensure_ascii=False,
                allow_nan=False,
                indent=None if a.batch else 2,
            )
        )


if __name__ == "__main__":
    main()
