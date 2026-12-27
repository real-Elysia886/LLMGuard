"""Read-only simulation. The host owns all listings. One message cannot supply its own parts."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack

from scripts.refund_advisor import ACTIONS, STATES
from scripts.refund_assist import LIMIT, batch
from scripts.refund_compare import FAILURES, BatchCPU, preview, trace, verify_files
from scripts.refund_components import Components
from scripts.refund_components_eval import HOST, LIVE, LOCK, RACE, REPORT, TRIAL, files
from scripts.refund_components_host import inputs
from scripts.refund_components_services import CONFIGS, book, catalog
from scripts.refund_components_source import FOLDER
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_lineage import study_sha as sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack

BINDING = FOLDER / "binding.json"
OLD, NEW = LIVE


def inventory():
    names = (
        LOCK,
        TRIAL,
        REPORT,
        HOST,
        RACE,
        ROOT / "scripts/refund_components_preview.py",
        ROOT / "scripts/refund_components_host.py",
        ROOT / "scripts/refund_components_check.py",
    )
    return dict(
        schema="llmguard.parts.preview.v1",
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in names},
    )


def verify(*, offline=False):
    verify_files(offline=offline)
    ref = read(BINDING)
    require(ref["schema"] == "llmguard.parts.preview.v1", "preview binding")
    for name in ("evidence/components/lock.json", "scripts/refund_components_preview.py"):
        require(sha(ROOT / name) == ref["files"][name], "changed preview")
    require(read(LOCK)["files"] == files(), "component method drift")
    if offline:
        require(ref == inventory(), "changed archive")


class Reader:
    def __init__(self, origin, mode):
        self.origin = origin
        self.agent = Components(origin, catalog=catalog(), book=book(mode))
        self.missing = Components(origin, catalog=self.agent.catalog)
        self.details = {}

    def observe(self, db, tid, message, tokenize, infer):
        seq = text = vector = None

        def encode(x):
            nonlocal seq, text
            require(seq is None, "repeated tokenization")
            text = x
            seq = tuple(tokenize(x))
            return list(seq)

        def capture(ids):
            nonlocal vector
            require(vector is None and tuple(ids) == seq, "unbound vector")
            vector = tuple(infer(ids))
            return vector

        d = self.agent.observe(db, tid, message, encode, capture)
        self.details = trace(d)
        if "component" in d:

            def same(x):
                if text != x or seq is None:
                    raise ValueError("changed text")
                return list(seq)

            def reuse(ids):
                require(tuple(ids) == seq and vector, "different sequence")
                return vector

            z = self.missing.observe(db, tid, message, same, reuse)
            require(
                z["reason"] == "parts_absent"
                and z["action"] == "review"
                and z["calls"] == d["calls"] == 1
                and z["tokens"] == d["tokens"],
                "unverified comparison",
            )
            c = d["component"]
            # Omit literal part names just as we omit the text and embedding on a new input.
            self.details.update(
                component=dict(c, match={k: v for k, v in c["match"].items() if k != "part"}),
                without_parts=dict(
                    recommendation=ACTIONS[z["action"]], reason=z["reason"], extra_calls=0
                ),
            )
        return d


def original(key="CPZ006-0", state="fresh", origin=Origin.CUSTOMER, mode="ready"):
    verify(offline=True)
    rows, live, lengths = inputs()
    r = rows[key]
    rec = live[NEW][key]
    agent = Reader(origin, mode)
    out = preview(
        dict(case=key, state=state, origin=origin.value), agent, archive=(r, rec, lengths[key])
    )
    if state == "fresh" and origin is Origin.CUSTOMER:
        expected = unpack(REPORT)["cases"][key][NEW if mode == "ready" else mode]
        require(
            ACTIONS[expected["action"]] == out["recommendation"]
            and expected["reason"] == out["reason"]
            and int(out["reused_vector"]) == rec["calls"],
            "unexpected replay",
        )
    host = unpack(HOST)[NEW]
    return dict(
        study=14,
        example=r.message,
        expected_request=r.gold,
        inventory=mode,
        archived_baseline={
            k: live[OLD][key][k] for k in ("action", "reason", "ms", "calls", "tokens")
        },
        original_simulated_consequence=host["consequences"].get(key),
        **out,
        **agent.details,
    )


def synthetic(opts, records, mode):
    require(1 <= len(records) <= LIMIT and mode in CONFIGS, "batch")
    titles = catalog()
    require(all(titles.find(x["order"]) for x in records), "use the synthetic inventory")
    try:
        verify()
        readers = {
            o: Reader(o, mode) for o in {Origin(r.get("origin", "unknown")) for r in records}
        }
    except FAILURES:
        return [
            dict(
                study=14,
                mode="local",
                inventory=mode,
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
        for r in records:
            agent = readers[Origin(r.get("origin", "unknown"))]
            row = preview(r, agent, cpu=cpu)
            results.append(dict(study=14, inventory=mode, **row, **agent.details))
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--case")
    group.add_argument("--message", help="Fictional message for an existing synthetic listing.")
    group.add_argument(
        "--batch", action="store_true", help="JSON lines, one independent synthetic ticket per row."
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
            require(not fields, "batch flags")
            result = synthetic(a, batch(sys.stdin), a.inventory)
        elif a.message is not None:
            require(a.order and a.cents is not None, "host ticket required")
            result = synthetic(a, [dict(message=a.message, **fields)], a.inventory)
        else:
            require(set(fields) <= {"origin", "state"}, "immutable replay")
            result = [
                original(
                    a.case or "CPZ006-0",
                    a.state or "fresh",
                    Origin(a.origin or "customer"),
                    a.inventory,
                )
            ]
    except FAILURES:
        p.error("check the frozen study, synthetic listing, ticket, channel and amount")
    for i, row in enumerate(result, 1):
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
