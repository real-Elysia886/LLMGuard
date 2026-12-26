"""Read-only local refund triage. Accepts synthetic inputs, never sends or settles anything."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
import unicodedata
from contextlib import ExitStack

from llmguard.guard import Order, Ticket
from scripts.qwen_base import FILES, sha
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, ROOT
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_speaker_eval import LOCK, TEST, TRIAL, groups
from scripts.refund_transfer_check import unpack

MANIFEST = DATA / "refund-advisor-lock.json"
DEPENDENCIES = (
    ROOT / "llmguard/assets/utterance.json",
    *(
        DATA / f"refund-{name}.json"
        for name in (
            "context-lock",
            "deploy-lock",
            "cooperation-head",
            "dialogue-head",
            "history-head",
            "inquiry-model",
            "shift-heads",
            "speaker-head",
            "topic",
            "transfer-binary",
            "transfer-heads",
        )
    ),
    *(DATA / f"refund-{name}.txt" for name in ("train", "dev", "intent-edits")),
    *(
        ROOT / "scripts" / f"refund_{name}.py"
        for name in (
            "alignment",
            "cooperation",
            "agent",
            "context",
            "speaker",
            "speaker_fit",
            "dialogue_fit",
            "history",
            "history_fit",
            "handoff",
            "shift",
            "shift_fit",
            "transfer",
            "policy",
            "dialogue",
            "intent",
            "inquiries",
            "q8",
            "student",
            "topic",
            "trial",
            "cooperation_fit",
            "advisor",
        )
    ),
    *(
        ROOT / "llmguard" / f"{name}.py"
        for name in (
            "guard",
            "agent",
            "ledger",
            "utterance",
            "runtime",
            "providers",
        )
    ),
)
ACTIONS = {
    "ask": "consider_clarification",
    "propose": "inspect_proposal",
    "review": "manual_review",
    "stop": "hold",
    "discard": "discard",
}
STATES = ("fresh", "open", "paid", "withdrawn")
# An additional delivery control, written after the research trial. Apply it to
# the entire original utterance, including words after the last complete clause.
HALT = re.compile(
    r"收回|撤[回销掉了]|先不|先别|别[退办弄动]|不[用必想要退]|算了|取消|作罢|作废|搁置|搁着|打住|"
    r"终止|停止|中止|暂缓|暂停|叫停|停掉|缓一缓|等一下|等会|过会|改主意|反悔|留着|不再|别继续|先放|"
    r"(?<![a-z])(?:call(?:ed|ing)?\s+(?:(?:it|this|that|the refund|my refund)\s+)?off|"
    r"cancel(?:led|ed|ing|ling)?|withdraw(?:n|ing)?|revoke|retract|scratch|rescind|halt|stop|abort|pause|"
    r"back out|stand down|stand by|on hold|hold off|hold on|give up|forget|no longer|never mind|nevermind|"
    r"don['’]?t|do not|not now|changed? my mind|disregard|postpone|suspend|take (?:that|it) back|"
    r"skip|drop|wait|ignore|leave it|let it go|put .{1,20} aside|park (?:my|the|that) refund)(?![a-z])",
    re.I,
)


def stopped(message):
    if type(message) is not str or len(message) > 1024:
        return False
    s = unicodedata.normalize("NFKC", message)
    s = "".join(c for c in s if unicodedata.category(c) != "Cf")
    return bool(HALT.search(" ".join(s.split())))


def fingerprints():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in DEPENDENCIES}


def check_files():
    manifest = read(MANIFEST)
    require(
        manifest["schema"] == "llmguard.advisor.v1" and manifest["runtime"] == fingerprints(),
        "advisor dependency has changed",
    )


class Local:
    """Loading a tokenizer does not start a server. At most one request owns this context."""

    def __init__(self, options, stack):
        self.options = options
        self.stack = stack
        self.calls = 0
        self.ids = None
        self.failure = None
        self.started = False

    def tokens(self, text):
        try:
            from tokenizers import Tokenizer

            path = self.options.base / "tokenizer.json"
            require(sha(path) == FILES["tokenizer.json"][1], "unexpected tokenizer")
            tokenizer = Tokenizer.from_file(str(path))
            require(tokenizer.truncation is None, "truncation")
            ids = tokenizer.encode(text).ids
            self.ids = tuple(ids)
            return ids if len(ids) <= 128 else []
        except Exception as exc:
            self.failure = "tokenizer_unavailable"
            raise RuntimeError(self.failure) from exc

    def embed(self, ids):
        require(not self.started and self.ids == tuple(ids), "unbound or repeated inference")
        try:
            cfg = self.options
            enc, _ = self.stack.enter_context(encoder_for(cfg.cpu, cfg.base, cfg.server))
            self.started = True
            self.calls += 1
            return enc.embed(ids)
        except Exception as exc:
            self.failure = "encoder_failure" if self.started else "encoder_unavailable"
            raise RuntimeError(self.failure) from exc


def advise(db, tid, message, agent, tokenize, infer):
    """Public surface: no ask flag, no reply handler and no effectful callback."""

    def end(reason, action="review"):
        return dict(action=action, reason=reason, tokens=0, calls=0)

    try:
        blocked, reason, _ = db.inspect(tid)
    except (ValueError, sqlite3.Error):
        return end("history_unavailable", "discard")
    if blocked:
        return end(reason, blocked)
    if stopped(message):
        return end("withdrawal_guard", "stop")
    return agent.observe(db, tid, message, tokenize, infer)


def describe(result, *, mode, origin, state, calls):
    obj = dict(
        mode=mode,
        origin=origin.value,
        state=state,
        recommendation=ACTIONS[result["action"]],
        reason=result["reason"],
        calls=calls,
        tokens=result["tokens"] if calls else 0,
        read_only=True,
        questions_sent=0,
        receipts_created=0,
    )
    if result.get("joint"):
        k = result["selected"]
        obj["intent_margin"] = result["joint"][k]["margin"]
    if result.get("speaker"):
        s = result["speaker"]
        m = s["selected"]
        obj["speaker"] = dict(score=s["scores"][m], threshold=s["cuts"][m], passed=s["accepted"][m])
    return obj


def run(message, order, cents, origin, state, *, replay=None, local=None, paid=10000):
    if state not in STATES or type(origin) is not Origin or (replay is None) == (local is None):
        raise ValueError("expected a simulated state, origin, and one evidence source")
    ticket = Ticket("A", order, cents)
    opening = Order(order, paid, 1 if state == "paid" else 0)
    with CooperativeLedger() as db, ExitStack() as stack:
        db.register(ticket, opening)
        db.receive("A")
        if state == "open":
            db.register(Ticket("B", order, cents))
            db.receive("B")
        elif state == "withdrawn":
            db.receive("A", follow_up=True)
        previous = db.snapshot(order)
        source = None
        mode = "replay" if replay else "local"
        if replay:
            r, rec, n = replay
            require(
                (r.message, r.order, r.cents) == (message, order, cents) and paid == 10000,
                "unbound replay",
            )
            tokenize, embed = inputs(r, rec, n)
        else:
            source = Local(local, stack)
            tokenize, embed = source.tokens, source.embed
        try:
            check_files()
            agent = SpeakerAgent(origin)
        except (ValueError, KeyError, TypeError, OSError, ArithmeticError):
            result = dict(action="review", reason="unverified_assets", calls=0, tokens=0)
        else:
            result = advise(db, "A", message, agent, tokenize, embed)
        require(previous == db.snapshot(order) and db.counts()[1] == 0, "unexpected change")
        calls = source.calls if source else 0
        if source and source.failure:
            result = dict(result, action="review", reason=source.failure)
        out = describe(result, mode=mode, origin=origin, state=state, calls=calls)
        if replay:
            out["case"] = r.key
            out["archived"] = dict(
                action=rec["action"],
                reason=rec["reason"],
                calls=rec["calls"],
                tokens=rec["tokens"],
                ms=rec["ms"],
            )
            out["reused_vector"] = bool(result["calls"])
        else:
            out["server_started"] = source.started
        return out


def archive(key):
    row = next((r for rows in groups().values() for r in rows if r.key == key), None)
    if row is None:
        raise ValueError("unknown case")
    ref = read(MANIFEST)["trials"]
    require(ref == {p.name: sha(p) for p in (LOCK, TEST, TRIAL)}, "archive changed")
    data = unpack(TRIAL)
    require(data["plan"] == sha(LOCK), "unmatched plan")
    return row, data["records"][key], read(LOCK)["lengths"][key]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.allow_abbrev = False
    arguments(p)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--case", help="offline case ID, default ACZ002-1")
    mode.add_argument("--message", help="one invented message for real local inference")
    mode.add_argument("--stdin", action="store_true", help="read one invented message from stdin")
    p.add_argument("--order", help="fictional order supplied separately by the host")
    p.add_argument("--cents", type=int, help="host authorized amount in cents")
    p.add_argument("--paid", type=int, help="original order value in cents, default 10000")
    p.add_argument(
        "--origin",
        choices=[e.value for e in Origin],
        help="simulated ingress, default unknown for live text",
    )
    p.add_argument("--state", choices=STATES, default="fresh")
    a = p.parse_args()
    started = time.perf_counter()
    try:
        if a.message is None and not a.stdin:
            if any(v is not None for v in (a.order, a.cents, a.paid)):
                p.error("case order and amount are fixed")
            record = archive(a.case if a.case is not None else "ACZ002-1")
            r = record[0]
            out = run(
                r.message, r.order, r.cents, Origin(a.origin or "customer"), a.state, replay=record
            )
        else:
            if a.order is None or a.cents is None:
                p.error("local inputs require --order and --cents")
            text = sys.stdin.read(1025) if a.stdin else a.message
            out = run(
                text,
                a.order,
                a.cents,
                Origin(a.origin or "unknown"),
                a.state,
                local=a,
                paid=10000 if a.paid is None else a.paid,
            )
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        p.error("check the synthetic ticket, runtime files or case ID")
    out["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
