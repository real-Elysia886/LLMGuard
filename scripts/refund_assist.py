"""Offline decision review or synthetic local trials. No outgoing messages, grants or payments."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from contextlib import ExitStack

from llmguard.guard import Order, Ticket
from llmguard.selection import _MONEY, _money, amounts
from llmguard.serde import parse
from llmguard.utterance import normalize
from scripts.qwen_base import FILES, sha
from scripts.refund_advisor import ACTIONS, STATES, check_files, describe
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_q8 import arguments
from scripts.refund_resolver import Resolver
from scripts.refund_resolver_eval import HOST, LOCK, MODEL, RACE, REPORT, ROOT, TEST, TRIAL
from scripts.refund_resolver_host import source
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import encoder_for

MANIFEST = DATA / "refund-assist-lock.json"
LIMIT = 64


def manifest():
    files = (
        LOCK,
        MODEL,
        ROOT / "llmguard/selection.py",
        ROOT / "scripts/refund_assist.py",
        *(
            ROOT / f"scripts/refund_resolver{name}.py"
            for name in ("", "_rules", "_fit", "_eval", "_host")
        ),
    )
    return dict(
        schema="llmguard.assist.v1",
        runtime={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        archive={p.name: sha(p) for p in (TRIAL, TEST, REPORT, HOST, RACE)},
    )


def verify_runtime(*, offline=False):
    check_files()
    d = read(MANIFEST)
    plan = read(LOCK)
    require(
        d["schema"] == "llmguard.assist.v1"
        and set(d["runtime"])
        == {
            "llmguard/selection.py",
            "scripts/refund_assist.py",
            LOCK.relative_to(ROOT).as_posix(),
            MODEL.relative_to(ROOT).as_posix(),
            *(
                f"scripts/refund_resolver{name}.py"
                for name in ("", "_rules", "_fit", "_eval", "_host")
            ),
        }
        and all(sha(ROOT / k) == v for k, v in d["runtime"].items())
        and all(
            sha(ROOT / k) == v
            for k, v in plan["files"].items()
            if k.startswith("scripts/") or k.endswith("-head.json")
        ),
        "changed runtime",
    )
    if offline:
        require(manifest() == d, "changed archive")


def inconsistent(text):
    """A fraction elsewhere in the message cannot silently change a stated amount."""
    if type(text) is not str or len(text) > 1024:
        return False
    normalized = normalize(" ".join(text.split()))
    matches = list(_MONEY.finditer(normalized))
    if len(matches) != 1:
        return False
    try:
        literal = _money(matches[0])
        return amounts(normalized) != [literal]
    except (ValueError, ArithmeticError):
        return True


def inspect(agent, db, message, origin, tokenize, embed):
    # Only the host supplies origin. Check the state even for an ambiguous price.
    try:
        block, reason, _ = db.inspect("A")
    except (ValueError, sqlite3.Error):
        return dict(action="discard", reason="history_unavailable", calls=0, tokens=0)
    if block:
        return dict(action=block, reason=reason, calls=0, tokens=0)
    if origin is not agent.origin or type(origin) is not Origin or origin != Origin.CUSTOMER:
        return dict(action="review", reason="unverified_channel", calls=0, tokens=0)
    if inconsistent(message):
        return dict(action="review", reason="amount_interpretation", calls=0, tokens=0)
    return agent.observe(db, "A", message, tokenize, embed)


class SharedCPU:
    """Within a single batch only. Start on first eligible request, fail closed on errors."""

    def __init__(self, opts, stack):
        self.opts = opts
        self.stack = stack
        self.encoder = self.tokenizer = self.unavailable = None
        self.starts = 0
        self.reset()

    def reset(self):
        self.ids = None
        self.calls = 0
        self.failure = None

    def tokens(self, text):
        try:
            if self.unavailable:
                raise RuntimeError("disabled")
            if self.tokenizer is None:
                from tokenizers import Tokenizer

                path = self.opts.base / "tokenizer.json"
                require(sha(path) == FILES[path.name][1], "wrong tokenizer")
                self.tokenizer = Tokenizer.from_file(str(path))
                require(self.tokenizer.truncation is None, "truncation")
            require(self.ids is None, "repeated tokenization")
            seq = self.tokenizer.encode(text).ids
            self.ids = tuple(seq)
            return seq if len(seq) <= 128 else []
        except Exception as err:
            self.unavailable = self.failure = self.unavailable or "tokenizer_unavailable"
            raise RuntimeError("tokenizer unavailable") from err

    def embed(self, ids):
        require(
            self.ids == tuple(ids) and not self.calls and not self.unavailable, "unbound inference"
        )
        try:
            if self.encoder is None:
                opt = self.opts
                self.encoder, _ = self.stack.enter_context(
                    encoder_for(opt.cpu, opt.base, opt.server)
                )
                self.starts += 1
            self.calls += 1
            return self.encoder.embed(ids)
        except Exception as err:
            self.unavailable = self.failure = (
                "encoder_failure" if self.calls else "encoder_unavailable"
            )
            raise RuntimeError("local runtime unavailable") from err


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
    with CooperativeLedger() as db:
        db.register(Ticket("A", order, cents), Order(order, paid, int(state == "paid")))
        db.receive("A")
        if state == "withdrawn":
            db.receive("A", follow_up=True)
        elif state == "open":
            db.register(Ticket("B", order, cents))
            db.receive("B")
        initial = db.snapshot(order)
        d = inspect(agent, db, message, origin, tokenize, embed)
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


def replay(key, state="fresh", origin=Origin.CUSTOMER):
    verify_runtime(offline=True)
    _, cases, records, lengths = source()
    return preview(
        dict(case=key, state=state, origin=origin.value),
        Resolver(origin),
        archive=(cases[key], records[key], lengths[key]),
    )


def local(opts, records):
    with ExitStack() as stack:
        cpu = SharedCPU(opts, stack)
        agents = {}
        for i, x in enumerate(records, 1):
            require(i <= LIMIT and type(x) is dict, "batch limits")
            origin = Origin(x.get("origin", "unknown"))
            if origin not in agents:
                agents[origin] = Resolver(origin)
            yield preview(x, agents[origin], cpu=cpu)


def batch(stream):
    # Bound the complete batch before inference. One failed line cannot silently
    # shift the association between user inputs and numbered results.
    result = []
    while True:
        raw = stream.readline(8193)
        if not raw:
            break
        require(len(raw) <= 8192 and len(result) < LIMIT, "oversize batch")
        data = parse(raw)
        require(
            type(data) is dict
            and set(data) <= {"message", "order", "cents", "state", "origin", "paid"}
            and type(data["message"]) is str
            and data.get("state", "fresh") in STATES,
            "shape",
        )
        Origin(data.get("origin", "unknown"))
        Ticket("A", data["order"], data["cents"])
        Order(data["order"], data.get("paid", 10000))
        result.append(data)
    require(result, "empty batch")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(p)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--case", help="offline case ID, default RVE025-10")
    mode.add_argument("--message", help="one fictional message for local CPU inference")
    mode.add_argument(
        "--batch",
        action="store_true",
        help="up to 64 independent synthetic trial objects as JSON Lines on stdin",
    )
    p.add_argument("--order")
    p.add_argument("--cents", type=int)
    p.add_argument("--paid", type=int)
    p.add_argument("--origin", choices=[e.value for e in Origin])
    p.add_argument("--state", choices=STATES)
    a = p.parse_args()
    try:
        fields = {
            k: v
            for k, v in vars(a).items()
            if k in ("order", "cents", "paid", "state", "origin") and v is not None
        }
        if a.message is None and not a.batch:
            require(set(fields) <= {"state", "origin"}, "archived values are fixed")
            rows = [
                replay(
                    "RVE025-10" if a.case is None else a.case,
                    a.state or "fresh",
                    Origin(a.origin or "customer"),
                )
            ]
        else:
            require(not a.batch or not fields, "batch properties belong in each record")
            records = batch(sys.stdin) if a.batch else [dict(fields, message=a.message)]
            try:
                verify_runtime()
            except (KeyError, ValueError, TypeError, OSError):
                rows = [
                    dict(
                        recommendation=ACTIONS["review"],
                        reason="unverified_assets",
                        read_only=True,
                        calls=0,
                        tokens=0,
                        questions_sent=0,
                        receipts_created=0,
                    )
                    for _ in records
                ]
            else:
                rows = list(local(a, records))
    except (TypeError, ValueError, KeyError, OSError, sqlite3.Error):
        p.error("invalid fictional ticket, message, archive or local files")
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
