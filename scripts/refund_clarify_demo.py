"""Run the research heads on a fresh synthetic dialogue, with no approval or commit."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from llmguard.audit import reconcile
from llmguard.guard import Order, Ticket
from llmguard.live import handle_request
from llmguard.session import Ledger
from llmguard.verify import verify
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify import OPTIONS, decide, lexical, predict, select
from scripts.refund_clarify_collect import DATA, check, digest, load, serve, sources, unpack

HEADS = "4693f8e97e85522f407ddd768775f6d41c28fefac9573ec3e1ddd8d297d5d13a"
READERS = ("words", "base", "adapted", "task", "general")


def dialogue(
    arm: str,
    ticket: Ticket,
    request: str,
    *,
    reply: str | None = None,
    grant: int | None = None,
    folder: Path = DATA,
) -> dict[str, Any]:
    if arm not in READERS or (reply is None) != (grant is None):
        raise ValueError("choose a reader and provide both reply and reply grant")
    if grant is not None and (type(grant) is not int or not 0 <= grant <= ticket.authorized_cents):
        raise ValueError("reply cannot increase the grant")
    lock = load(folder / "lock.json.gz")
    heads = load(folder / "heads.json.gz")
    check(
        digest(heads) == HEADS and heads["lock"] == digest(lock) and lock["files"] == sources(),
        "research source or model version mismatch",
    )
    calls: list[dict[str, Any]] = []
    with ExitStack() as stack, Ledger() as db:
        db.register(ticket, Order(ticket.order_id, 10000))
        runner = None
        tokenizer = None

        def reader(text: str) -> str:
            nonlocal runner, tokenizer
            info: dict[str, Any] = {"reader": arm, "masked": text}
            calls.append(info)
            if arm == "words":
                x = lexical(text)
            else:
                ids = []
                if arm != "general":
                    from tokenizers import Tokenizer

                    if tokenizer is None:
                        path = BASE / "tokenizer.json"
                        check(sha(path) == lock["tokens"], "wrong tokenizer")
                        tokenizer = Tokenizer.from_file(str(path))
                    ids = tokenizer.encode(text).ids
                    check(1 <= len(ids) <= 128 and ids[-1] == 151643, "token budget")
                if runner is None:
                    ready, runner = stack.enter_context(serve(arm, lock))
                    info["startup_ms"] = ready
                row = runner(text, ids)
                info.update(ms=row["ms"], tokens=row["usage"])
                if arm == "general":
                    check(type(row["out"]) is int, "invalid label")
                    info["decision"] = OPTIONS[row["out"]]
                    return decide(text, row["out"])
                x = unpack(row["out"])
            model = heads["arms"][arm]
            scores = predict(model["head"], x)
            threshold = model["selected"]["threshold"]
            index = select(scores, threshold)
            info.update(decision=OPTIONS[index], ask_score=scores[0], threshold=threshold)
            return decide(text, index)

        turns = [handle_request(db, ticket.ticket_id, request, clarifier=reader)]
        if reply is not None and grant is not None and turns[0]["execution"]["next"] == "reissue":
            child = Ticket(
                "FOLLOW" if ticket.ticket_id != "FOLLOW" else "FOLLOW2", ticket.order_id, grant
            )
            db.reissue(ticket, child, turns[0]["execution"]["revision"])
            turns.append(handle_request(db, child.ticket_id, reply, clarifier=reader))
        audit = verify(reconcile(db, ticket.order_id))
        check(not audit["receipts"] and audit["remaining_cents"] == 10000, "unexpected receipt")
        return dict(
            arm=arm,
            calls=calls,
            turns=turns,
            reply_skipped=reply is not None and len(turns) == 1,
            receipts=0,
            remaining_cents=audit["remaining_cents"],
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=READERS, default="words")
    p.add_argument("--order", default="Q701")
    p.add_argument("--grant", type=int, default=2000, help="host authorization in cents")
    p.add_argument("--request", default="Q701 请退款。")
    p.add_argument("--reply")
    p.add_argument("--reply-grant", type=int)
    c = p.parse_args()
    result = dialogue(
        c.arm, Ticket("MAIN", c.order, c.grant), c.request, reply=c.reply, grant=c.reply_grant
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
