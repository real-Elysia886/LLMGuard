"""Inspect one live-study ticket or run a fresh simulated intake with the same resident models."""

from __future__ import annotations

import argparse
import json

from llmguard.agent import validate_request
from llmguard.form_session import FormLedger
from llmguard.guard import Ticket
from llmguard.present_amount import PresentAmountLedger
from scripts.refund_clarify_collect import check, digest, load
from scripts.refund_v9_demo import dialogue
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v10_collect import FOLDER, V9, readers, replay, tokenizer, verify_lock
from scripts.refund_v10_data import scenes
from scripts.refund_v10_live import PHASES, ROUTES, measure, resident


def models_checked():
    lock = load(FOLDER / "lock.json.gz")
    verify_lock(lock)
    heads = readers(FOLDER, lock)
    report = load(FOLDER / "report.json.gz")
    check(report["lock"] == digest(lock) and report["heads"] == digest(heads), "experiment binding")
    return lock, heads, report


def recorded(route, example, kind, phase):
    c = next((s for s in scenes() if s.key == example), None)
    if c is None or kind not in BRANCHES:
        raise ValueError("unknown group or branch")
    lock, heads, report = models_checked()
    doc = load(FOLDER / f"{route}-{phase}.json.gz")
    check(digest(doc) == report["results"][phase]["arms"][route]["source"], "run changed")
    row = doc["rows"][c.key + "-" + kind]
    trace = replay(c, kind, ROUTES[route], heads, lock, row)
    return dict(
        mode="recorded",
        route=route,
        phase=phase,
        example=example,
        branch=kind,
        opening=c.messages["background" if kind == "background" else "request"],
        scripted_reply=None if kind == "background" else c.messages[kind],
        delivered_reply=trace["asked"] and kind != "background",
        restatement=c.messages["refund"] if trace["sent"] else None,
        observations=[{k: v for k, v in r.items() if k != "out"} for r in row["calls"]],
        trace=trace,
        receipts=0,
        measured_ms=row["ms"],
    )


def fresh(route, order, grant, request, reply=None, restatement=None, *, present=False):
    if type(grant) is not int or not 0 < grant <= 10000:
        raise ValueError("simulated grant must be 1 to 10000 cents")
    if restatement is not None and reply is None:
        raise ValueError("supply the reply before its restatement")
    for message in (request, reply, restatement):
        if message is not None:
            validate_request(message)
    ticket = Ticket("MAIN", order, grant)
    _, heads, _ = models_checked()
    tok = tokenizer()
    spec = load(V9 / "lock.json.gz")["spec"]
    names = ROUTES[route]
    observations = []
    with resident(names, spec) as (svcs, startup, _):

        def read(text, index):
            name = names[index]
            obs = measure(svcs[name], name, tok, text, index == 0, heads[index].get(name))
            observations.append({k: v for k, v in obs.items() if k != "out"})
            if obs["value"] is None:
                raise ValueError("no valid choice")
            return bool(obs["value"])

        result = dialogue(
            ticket,
            request,
            reply,
            restatement,
            lambda t: read(t, 0),
            lambda t: read(t, 1),
            modal=True,
            ledger=PresentAmountLedger if present else FormLedger,
        )
    return dict(
        mode="live",
        present=present,
        route=route,
        resident=list(startup),
        startup=startup,
        observations=observations,
        **result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=ROUTES, default="shared")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", help="recorded group, e.g. P00-zh")
    group.add_argument("--request", help="new synthetic customer message, needs local weights")
    p.add_argument("--branch", choices=BRANCHES)
    p.add_argument("--phase", choices=PHASES)
    p.add_argument("--order")
    p.add_argument("--grant", type=int, help="independent synthetic authorization in cents")
    p.add_argument(
        "--present",
        action="store_true",
        help="opt in to the post-study English reply check for new inputs only",
    )
    p.add_argument("--reply")
    p.add_argument("--restatement", help="independent customer confirmation, never generated")
    args = p.parse_args()
    if args.example is not None:
        if args.present or any(
            v is not None for v in (args.order, args.grant, args.reply, args.restatement)
        ):
            p.error("recorded examples cannot be combined with new data")
        value = recorded(args.route, args.example, args.branch or "chosen", args.phase or "first")
    else:
        if args.branch or args.phase or not args.order or not args.grant:
            p.error("new input requires --order and --grant, without --branch or --phase")
        value = fresh(
            args.route,
            args.order,
            args.grant,
            args.request,
            args.reply,
            args.restatement,
            present=args.present,
        )
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
