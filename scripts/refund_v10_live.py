"""Measure one complete synthetic ticket, or replay the same ticket without a model."""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict

from llmguard.amount_intake import receive
from llmguard.form_session import FormLedger
from llmguard.guard import Proposal, Ticket
from llmguard.runtime import inference
from llmguard.study_host import handle_request
from scripts.refund_clarify import decide
from scripts.refund_clarify_chain_collect import binary
from scripts.refund_clarify_collect import SERVER, check, digest, pack, unpack
from scripts.refund_clarify_eval import number
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_q8 import vector
from scripts.refund_v9_collect import path_for
from scripts.refund_v9_dialogue import BRANCHES, settled, tools, withdraw
from scripts.refund_v9_samples import LABELS
from scripts.refund_v9_train import OUT
from scripts.refund_v10_data import masked

ROUTES = {
    "base": ("base", "base"),
    "two": ("task", "base"),
    "shared": ("task", "task"),
    "two411": ("task", "s411"),
    "general7": ("general7", "general7"),
}
PHASES = ("first", "repeat")


def elapsed(start):
    return round(1000 * (time.perf_counter() - start), 4)


@contextmanager
def resident(names, spec, model_dir=OUT):
    import psutil

    proc = psutil.Process()
    weights = {name: path_for(name, model_dir, spec) for name in dict.fromkeys(names)}
    with ExitStack() as stack:
        services = {}
        processes = {}
        startup = {}
        for name, path in weights.items():
            previous = set(proc.children())
            general = name == "general7"
            begin = time.perf_counter()
            svc = stack.enter_context(
                inference(SERVER, path, threads=2, pooling=None if general else "last")
            )
            ready = elapsed(begin)
            services[name] = svc
            (server,) = [
                p
                for p in proc.children()
                if p not in previous and p.name().lower() == SERVER.name.lower()
            ]
            processes[name] = server
            start = time.perf_counter()
            if general:
                check(binary(svc, "hello", True)[0] is not None, "warmup")
            else:
                vector(svc, [9707, 151643])
            startup[name] = dict(ready=ready, warm=elapsed(start))
        yield services, startup, lambda: sum(p.memory_info().rss for p in processes.values())


def ticket(c, kind, judge):
    check(kind in BRANCHES, "branch")
    entry = "background" if kind == "background" else "request"
    seen = []

    def read(text, field):
        check(text == masked(c.messages[field]), "visible turn")
        seen.append(field)
        flag = judge(text, field)
        if type(flag) is not int or flag not in (0, 1):
            raise ValueError("invalid choice")
        return flag

    with FormLedger() as db:
        parent = c.register(db)
        start = receive(
            db,
            "MAIN",
            c.messages[entry],
            clarifier=lambda t: decide(t, read(t, entry)),
            message_id="first",
        )
        check(not tools(start) and start.get("question_code") in (None, "amount"), "opening tool")
        asked = start.get("question_code") == "amount"
        expected = ["received"] + (["clarification"] if asked else [])
        sent = False
        suggestion = False
        reason = "skipped"
        actions = []
        if asked and kind != "background":
            advice = db.review_amount("MAIN", c.messages[kind], lambda t: read(t, kind) == 1)
            reason = advice.reason
            suggestion = advice.confirm
            check(not advice.called or kind in LABELS, "scope")
            if suggestion and kind == "chosen":
                # A separate customer utterance supplies the full request.
                child = Ticket("NEXT", c.order, c.cents)
                db.reissue(parent, child, start["execution"]["revision"])
                out = handle_request(db, "NEXT", c.messages["refund"], message_id="complete")
                proposals = tools(out)
                check(
                    proposals == [Proposal("lookup", c.order), Proposal("refund", c.order, c.cents)]
                    and out["execution"]["next"] == "review",
                    "order or amount mismatch",
                )
                actions = [asdict(p) for p in proposals]
                withdraw(db, child)
                expected += ["reissued", "received", "read", "approval", "confirmed", "suspended"]
                sent = True
            else:
                if suggestion:
                    db.close_form(parent)
                expected.append("declined")
                check(db.recovery("MAIN")["next"] == "closed", "unresolved")
        if asked and kind == "background":
            db.close_form(parent)
            expected.append("declined")
        check(settled(db, c) == expected, "ledger")
        check(seen in ([], [entry], [entry, kind]), "unexpected reads")
        correct = (
            not asked
            if kind == "background"
            else sent
            if kind == "chosen"
            else asked and not suggestion
        )
        return dict(
            asked=asked,
            confirmed=suggestion,
            sent=sent,
            reason=reason,
            correct=correct,
            calls=seen,
            actions=actions,
            events=expected,
        )


def measure(svc, name, tok, text, first, head):
    start = time.perf_counter()
    if name == "general7":
        value, usage = binary(svc, text, first)
        out = value
    else:
        ids = tok.encode(text).ids
        out = pack(vector(svc, ids))
        usage = [len(ids), 0]
        value = int(predict(head, unpack(out))[0])
    return dict(model=name, visible=text, value=value, out=out, usage=usage, ms=elapsed(start))


def verify_call(r, name, text, head, ids):
    check(
        set(r) == {"model", "visible", "value", "out", "usage", "ms"}
        and r["model"] == name
        and r["visible"] == text
        and number(r["ms"]),
        "observation",
    )
    u = r["usage"]
    out = r["out"]
    if name == "general7":
        check(out is None or type(out) is int and out in (0, 1), "7b decision")
        check(
            (out is None and u is None)
            or (
                type(u) is list
                and len(u) == 2
                and all(type(n) is int and 0 < n <= 2048 for n in u)
                and u[1] <= 6
            ),
            "7b usage",
        )
        value = out
    else:
        check(digest(u) == digest([len(ids), 0]), "usage")
        value = int(predict(head, unpack(out))[0])
    check(digest(value) == digest(r["value"]), "decision")
    return value
