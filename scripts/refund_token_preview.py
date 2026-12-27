"""A fixed, research-only routing preview. No customer text, token IDs or vectors in local output."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from scripts.refund_advisor import ACTIONS, STATES
from scripts.refund_assist import LIMIT, SharedCPU, batch
from scripts.refund_compare import FAILURES, preview
from scripts.refund_components_book import Book
from scripts.refund_components_preview import verify as previous
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_lineage import study_sha as sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import require
from scripts.refund_token_agent import Tokens
from scripts.refund_token_check import LIMIT as MAX_SIZE
from scripts.refund_token_data import groups
from scripts.refund_token_eval import FOLDER, HOST, LOCK, RACE, REPORT, TRIAL, files
from scripts.refund_token_replay import NEW, OLD, callbacks
from scripts.refund_token_runtime import encoder
from scripts.refund_token_services import book, catalog
from scripts.refund_transfer_check import unpack

BINDING = FOLDER / "binding.json"
CONFIGS = ("ready", "absent")


def inventory():
    paths = (
        LOCK,
        TRIAL,
        REPORT,
        HOST,
        RACE,
        Path(__file__).resolve(),
        ROOT / "scripts/refund_token_host.py",
        ROOT / "scripts/refund_token_check.py",
        ROOT / "scripts/refund_dialogue_race.py",
        ROOT / "scripts/refund_dialogue_host.py",
        ROOT / "scripts/refund_handoff_host.py",
    )
    return dict(
        schema="llmguard.positions.preview.v1",
        files={p.resolve().relative_to(ROOT.resolve()).as_posix(): sha(p) for p in paths},
    )


def verify(*, offline=False):
    previous(offline=offline)
    ref = read(BINDING)
    require(
        ref["schema"] == "llmguard.positions.preview.v1"
        and all(
            sha(ROOT / k) == ref["files"][k]
            for k in ("evidence/token/lock.json", "scripts/refund_token_preview.py")
        )
        and read(LOCK)["files"] == files(),
        "unverified reader",
    )
    if offline:
        require(inventory() == ref, "unverified study")


class CPU(SharedCPU):
    """Start only on a validated call. Re-encode on the pinned reader to bind offsets."""

    def reset(self):
        super().reset()
        self.pending = None

    def tokens(self, text):
        ids = super().tokens(text)
        if ids:
            self.pending = text
        return ids

    def embed(self, ids):
        request = self.pending
        self.pending = None
        require(
            request and self.ids == tuple(ids) and not self.calls and not self.unavailable,
            "unbound request",
        )
        try:
            if self.encoder is None:
                self.tokenizer = None
                a = self.opts
                self.encoder = self.stack.enter_context(encoder(a.cpu, a.base, a.server))
                self.starts += 1
                self.tokenizer = self.encoder.tok
            require(self.encoder.tokens(request) == ids, "token sequence changed")
            self.calls += 1
            return self.encoder.embed(ids)
        except Exception as err:
            self.unavailable = self.failure = (
                "encoder_failure" if self.calls else "encoder_unavailable"
            )
            raise RuntimeError("local inference unavailable") from err


def position(note):
    out = dict(hold=note["reason"], initial=note["initial"], scope=note["scope"])
    if "prediction" in note:
        p = note["prediction"]
        out.update(
            readout=p["state"],
            score=p["scores"][p["state"]],
            cut=p["cut"],
            peak=max(p["outlier"]),
            maximum=p["maximum"],
            peak_span=p["peak_span"],
            no_token="ask" if p["scores"][p["state"]] >= p["cut"] else "review",
        )
    return out


class Reader:
    def __init__(self, origin, mode, archive=None):
        require(mode in CONFIGS and type(origin) is Origin, "unregistered configuration")
        self.origin = origin
        self.archive = archive
        self.agent = Tokens(
            origin,
            catalog=catalog(),
            book=book() if mode == "ready" else Book(),
            offline=archive is not None,
        )
        self.details = {}

    def observe(self, db, tid, message, tokenize, infer):
        if self.archive is not None:
            row, rec, n = self.archive
            require(message == row.message, "different message")
            tokenize, infer = callbacks(row, rec, n)
        d = self.agent.observe(db, tid, message, tokenize, infer)
        if "position" in d:
            self.details["predicate"] = position(d["position"])
        return d


def original(key="TKZ002-1", state="fresh", origin=Origin.CUSTOMER, mode="ready"):
    verify(offline=True)
    plan = read(LOCK)
    live = unpack(TRIAL, MAX_SIZE)["live"]
    require(key in plan["lengths"] and key in live[NEW], "unknown example")
    row = next(r for part in groups().values() for r in part if r.key == key)
    rec = live[NEW][key]
    data = (row, rec, plan["lengths"][key])
    reader = Reader(origin, mode, data)
    out = preview(dict(case=key, origin=origin.value, state=state), reader, archive=data)
    report = unpack(REPORT, MAX_SIZE)
    if state == "fresh" and origin is Origin.CUSTOMER:
        expected = report["cases"][key][NEW if mode == "ready" else "absent"]
        require(
            out["recommendation"] == ACTIONS[expected["action"]]
            and out["reason"] == expected["reason"]
            and int(out["reused_vector"]) == expected["calls"],
            "changed decision",
        )
    error = unpack(HOST, MAX_SIZE)[NEW]["consequences"].get(key)
    return dict(
        study=15,
        example=row.message,
        masked=row.text,
        eligible=row.gold,
        inventory=mode,
        previous={k: live[OLD][key][k] for k in ("action", "reason", "ms", "calls", "tokens")},
        inserted=next(
            (
                x["details"][key]["mark"]
                for x in report["localization"].values()
                if key in x["details"]
            ),
            None,
        ),
        original_simulated_consequence=error,
        **out,
        **reader.details,
    )


def synthetic(opts, records, mode="ready"):
    require(1 <= len(records) <= LIMIT and mode in CONFIGS, "batch")
    try:
        verify()
        titles = catalog()
        sources = {Origin(r.get("origin", "unknown")) for r in records}
        readers = {o: Reader(o, mode) for o in sources}
    except FAILURES:
        return [
            dict(
                study=15,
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
    require(all(titles.find(x["order"]) for x in records), "only synthetic tickets from this study")
    with ExitStack() as stack:
        cpu = CPU(opts, stack)
        result = []
        for r in records:
            reader = readers[Origin(r.get("origin", "unknown"))]
            out = preview(r, reader, cpu=cpu)
            result.append(dict(study=15, inventory=mode, **out, **reader.details))
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--case")
    group.add_argument("--message", help="Fictional request for a study order")
    group.add_argument("--batch", action="store_true", help="One independent ticket per JSON line")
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
                    a.case or "TKZ002-1",
                    a.state or "fresh",
                    Origin(a.origin or "customer"),
                    a.inventory,
                )
            ]
    except FAILURES:
        p.error("check the frozen evidence, synthetic order, state, origin and limits")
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
