"""Exercise the two-stage compact reader on a new synthetic request or one archived example.

No reader may choose a tool, money, grant, recipient or review outcome.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from llmguard.amount_intake import polite_amount, receive
from llmguard.audit import reconcile
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Ticket
from llmguard.runtime import inference
from llmguard.study_host import handle_request, prepare
from llmguard.verify import verify as audit
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify import decide
from scripts.refund_clarify_chain_collect import models
from scripts.refund_clarify_collect import SERVER, check, digest, load, pack, unpack
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_q8 import vector
from scripts.refund_v9_collect import FOLDER, NEW, path_for, tasks, validate_capture, verify
from scripts.refund_v9_data import scenes
from scripts.refund_v9_train import OUT

READERS = ("base", *NEW)


def dialogue(
    ticket: Ticket,
    first: str,
    reply: str | None,
    restatement: str | None,
    ask: Callable[[str], bool],
    answer: Callable[[str], bool],
    *,
    modal: bool = False,
    ledger: type[FormLedger] = FormLedger,
) -> dict[str, Any]:
    """The first call has a fixed amount question. A positive answer only invites confirmation."""
    if restatement is not None and reply is None:
        raise ValueError("a restatement requires a reply")
    if not 0 < ticket.authorized_cents <= 10000:
        raise ValueError("grant outside simulated order")
    calls = []

    def opening(text: str) -> str:
        if not (prepare(first).scope.question == "amount" or (modal and polite_amount(first))):
            return decide(text, 0)
        calls.append("open")
        decision = ask(text)
        if type(decision) is not bool:
            raise ValueError("expected a binary choice")
        return decide(text, int(decision))

    def reader(text: str) -> bool:
        calls.append("answer")
        return answer(text)

    with ledger() as db:
        tid = ticket.ticket_id
        db.register(ticket, Order(ticket.order_id, 10000))
        first_out = (
            receive(db, tid, first, clarifier=opening)
            if modal
            else handle_request(db, tid, first, clarifier=opening)
        )
        turns = [first_out]
        advice = None
        if first_out.get("question_code") == "amount" and reply is not None:
            advice = db.review_amount(tid, reply, reader)
            if advice.confirm and restatement is not None:
                # The separate synthetic customer turn is mandatory. Do not create
                # a successor on a new amount, a withdrawal, a quote or a query.
                plan = prepare(restatement).draft(None, None).proposal
                if (
                    plan
                    and plan.tool == "refund"
                    and plan.order_id == ticket.order_id
                    and plan.amount_cents == ticket.authorized_cents
                ):
                    child = Ticket(
                        "CONFIRM" if tid != "CONFIRM" else "FOLLOW",
                        ticket.order_id,
                        ticket.authorized_cents,
                    )
                    db.reissue(ticket, child, first_out["execution"]["revision"])
                    tid = child.ticket_id
                    turns.append(handle_request(db, tid, restatement))
                else:
                    db.close_form(ticket)
        record = reconcile(db, ticket.order_id)
        checked = audit(record)
        check(
            not checked["receipts"] and checked["remaining_cents"] == 10000, "unexpected settlement"
        )
        return dict(
            calls=calls,
            advice=asdict(advice) if advice else None,
            next=db.recovery(tid)["next"],
            events=[e["reason"] for e in record["events"]],
            receipts=len(checked["receipts"]),
            turns=turns,
        )


def run(arm, example, branch, order, grant, request, reply, restatement, modal=False):
    lock = load(FOLDER / "lock.json.gz")
    verify(lock)
    heads = load(FOLDER / "heads.json.gz")
    report = load(FOLDER / "report.json.gz")
    check(report["heads"] == digest(heads) and report["lock"] == digest(lock), "head provenance")
    check(report["sources"]["first"], "missing capture list")
    initial = models()[0]["arms"]["task"]
    second = heads["arms"][arm]
    observations = []
    if example:
        if any(v is not None for v in (request, reply, restatement, order, grant)):
            raise ValueError("archived rows cannot be combined with fresh inputs")
        scene = next((c for c in scenes() if c.key == example), None)
        if not scene:
            raise ValueError("unknown example")
        request = scene.messages["request"]
        reply = scene.messages[branch]
        order, grant = scene.order, scene.cents
        restatement = scene.messages["refund"] if branch == "chosen" else None
    else:
        if not order or not grant or not request:
            raise ValueError("provide order, grant in cents and initial request")
        from tokenizers import Tokenizer

        file = BASE / "tokenizer.json"
        check(
            sha(file) == lock["spec"]["tokenizer"] and sha(SERVER) == lock["spec"]["runtime"],
            "backend drift",
        )
        tok = Tokenizer.from_file(str(file))
        check(tok.truncation is None and tok.padding is None, "tokenizer settings")

    def read(source, text, kind, head):
        if example:
            doc = load(FOLDER / f"{source}-first.json.gz")
            validate_capture(doc, lock, source, "first", heads)
            check(digest(doc) == report["sources"]["first"][source], "capture provenance")
            key = example + "-" + kind
            check(tasks(source, "first")[key] == text, "archived input mismatch")
            x = unpack(doc["records"][key]["out"])
            info = dict(mode="recorded", model=source, key=key)
        else:
            ids = tok.encode(text).ids
            check(1 <= len(ids) <= 128 and ids[-1] == 151643, "token budget")
            weights = path_for(source, OUT, lock["spec"])
            start = time.perf_counter()
            with inference(SERVER, weights, threads=2, pooling="last") as svc:
                ready = time.perf_counter()
                x = unpack(pack(vector(svc, ids)))
                info = dict(
                    mode="live",
                    model=source,
                    ready_ms=round(1000 * (ready - start), 2),
                    first_call_ms=round(1000 * (time.perf_counter() - ready), 2),
                    tokens=len(ids),
                )
        flag, score = predict(head, x)
        observations.append(
            dict(**info, score=score, threshold=head["selected"]["threshold"], positive=flag)
        )
        return flag

    result = dialogue(
        Ticket("MAIN", order, grant),
        request,
        reply,
        restatement,
        lambda s: read("task", s, "request", initial),
        lambda s: read(arm, s, branch, second),
        modal=modal,
    )
    result["observations"] = observations
    result["host"] = "post-study" if modal else "v9"
    if example:
        check(len(observations) == len(result["calls"]), "missing observation")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=READERS, default="base")
    p.add_argument("--example", help="archived group such as N00-zh")
    p.add_argument(
        "--branch",
        choices=("chosen", "history", "ceiling", "unsure", "mismatch", "cancel"),
        default="chosen",
    )
    p.add_argument("--modal", action="store_true", help="Use the post-study polite-request repair")
    p.add_argument("--order")
    p.add_argument("--grant", type=int, help="positive integer cents, up to 10000")
    p.add_argument("--request")
    p.add_argument("--reply")
    p.add_argument("--restatement", help="separate complete confirmation by the synthetic customer")
    args = p.parse_args()
    if args.grant is not None and not 0 < args.grant <= 10000:
        p.error("grant must be bounded by the synthetic order")
    if not args.example and args.branch != "chosen":
        p.error("branch is only for recorded examples")
    print(json.dumps(run(**vars(args)), indent=2, ensure_ascii=False))
