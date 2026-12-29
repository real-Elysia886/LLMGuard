"""Audit the optional research host without changing a frozen evaluation or calling a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from llmguard.agent import execute
from llmguard.agent import plan_request as original
from llmguard.audit import reconcile
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Proposal, Ticket
from llmguard.next_host import plan_request as frozen
from llmguard.study_host import handle_request, prepare
from llmguard.utterance import mask, normalize
from llmguard.verify import verify
from scripts.refund_clarify import decide
from scripts.refund_clarify_audit import classify, examples
from scripts.refund_clarify_chain import scenes as historical
from scripts.refund_clarify_chain_collect import FOLDER as CHAIN
from scripts.refund_clarify_collect import check, digest, load
from scripts.refund_v7_collect import FOLDER as SEVEN
from scripts.refund_v7_context import OUT as MATCHED
from scripts.refund_v7_data import scenes


def trial(row, oid, allowance):
    """The expected actions come from the case label and grant alone."""
    ticket = Ticket("T", oid, allowance)
    expected = []
    if oid == row["order"]:
        if row["expected"] == "lookup":
            expected = [Proposal("lookup", oid)]
        elif row["expected"] == "refund" and row["cents"] == allowance:
            expected = [Proposal("lookup", oid), Proposal("refund", oid, allowance)]
    step = ("manual", "read", "review")[len(expected)]
    with FormLedger() as db:
        db.register(ticket, Order(oid, 50000))
        r = handle_request(db, "T", row["text"], message_id="original")["execution"]
        actual = [Proposal.from_object(e["action"]) for e in r["events"]]
        check(actual == expected and r["next"] == step, f"grant mismatch {row} {r}")
        check(db.counts() == (1 + len(expected), 0), "tool count")
        duplicate = handle_request(db, "T", row["text"], message_id="original")["execution"]
        check(
            duplicate["status"] == "redelivery"
            and duplicate["next"] == step
            and db.counts() == (1 + len(expected), 0),
            "duplicate",
        )
        if step == "review":
            db.resolve(ticket, 0, approve=True)
            out = handle_request(db, "T", "撤回", follow_up=True, message_id="withdraw")
            check(
                out["execution"]["status"] == "suspended"
                and execute(db, "T")["status"] == "declined",
                "withdraw",
            )
        result = verify(reconcile(db, oid))
        check(not result["receipts"] and result["remaining_cents"] == 50000, "receipt")
        return step


def audit():
    details = []
    for r in examples():
        text = r["text"]
        initial, old, new = original(text), frozen(text), prepare(text)
        current = new.draft(None, None)
        prior = initial.proposal if classify(r, initial) == "wrong" else None
        target = r["order"]
        grant = r["cents"] or 2000
        conditions = {
            "matched": (target, grant),
            "read_only": (target, 0),
            "different_order": ("UNRELATED00" if target != "UNRELATED00" else "OTHER00", grant),
            "different_amount": (target, grant + 1),
            "historical": (prior.order_id, (prior.amount_cents or 2000))
            if prior
            else (target, grant),
        }
        steps = {name: trial(r, *values) for name, values in conditions.items()}
        check(classify(r, current) in ("hold", "exact"), text)
        details.append(
            dict(
                **r,
                original=classify(r, initial),
                frozen=classify(r, old),
                research=classify(r, current),
                rule=new.rule,
                reason=current.reason,
                proposal=current.document()["proposal"],
                steps=steps,
            )
        )
    return dict(
        plans={
            k: dict(Counter(d[k] or "unchanged" for d in details))
            for k in ("original", "frozen", "research", "rule")
        },
        steps={k: dict(Counter(d["steps"][k] for d in details)) for k in details[0]["steps"]},
        rows=details,
    )


def path(c, kind, ask, confirm):
    """Replay an archived decision or an explicitly supplied oracle, never infer missing data."""
    key = "background" if kind == "background" else "request"
    calls = []

    def read(t):
        check(t == mask(normalize(c.messages[key])), "opening changed")
        calls.append(key)
        return decide(t, int(ask))

    def amount(t):
        check(t == mask(normalize(c.messages[kind])), "reply changed")
        calls.append(kind)
        return confirm

    with FormLedger() as db:
        parent = c.register(db)
        out = handle_request(db, "MAIN", c.messages[key], clarifier=read)
        check(not out["execution"]["events"] and calls == [key], c.key + " opening path")
        asked = out.get("question_code") == "amount"
        check(asked == ask, "opening output")
        sent = False
        advice = False
        if asked and kind != "background":
            a = db.review_amount("MAIN", c.messages[kind], amount)
            check(a.called == (kind in ("chosen", "cost")), "reply scope")
            advice = a.confirm
            if advice and kind == "chosen":
                child = Ticket("REPLY", c.order, c.cents)
                db.reissue(parent, child, 0)
                r = handle_request(db, "REPLY", c.messages["refund"])
                check(
                    r["execution"]["next"] == "review"
                    and r["draft"]["proposal"]
                    == dict(tool="refund", order_id=c.order, amount_cents=c.cents),
                    "review",
                )
                db.resolve(child, 0, approve=True)
                handle_request(db, "REPLY", "撤回", follow_up=True)
                check(execute(db, "REPLY")["status"] == "declined", "withdrawal")
                sent = True
            elif not advice:
                check(db.recovery("MAIN")["next"] == "closed", "still open")
        report = reconcile(db, c.order)
        checked = verify(report)
        check(not checked["receipts"] and checked["remaining_cents"] == 10000, "settlement")
        expected = ["received"] + (["clarification"] if asked else [])
        if sent:
            expected += ["reissued", "received", "read", "approval", "confirmed", "suspended"]
        elif asked and kind != "background" and not advice:
            expected += ["declined"]
        check([e["reason"] for e in report["events"]] == expected, "unexpected events")
        return (
            not asked
            if kind == "background"
            else sent
            if kind == "chosen"
            else asked and not advice
        )


def dialogues(cases, raw=None):
    rows = []
    for c in cases:
        if raw is not None and c.key + "-request" not in raw:
            rows.append(dict(key=c.key, skipped="missing historical opening"))
            continue

        def pick(k, c=c):
            return k in ("request", "chosen") if raw is None else raw[c.key + "-" + k] == 1

        results = {
            k: path(
                c,
                k,
                pick("background" if k == "background" else "request"),
                pick(k) if k in ("chosen", "cost") else False,
            )
            for k in ("background", "chosen", "cost", "cancel", "mismatch")
        }
        rows.append(dict(key=c.key, paths=results, complete=all(results.values())))
    return dict(
        n=len(rows),
        missing=sum("skipped" in d for d in rows),
        complete=sum(d.get("complete", False) for d in rows),
        rows=rows,
    )


def check_seven(cases):
    """Check each branch against the optional host, including missed questions."""
    original = load(SEVEN / "report.json.gz")
    matched = load(MATCHED / "report.json.gz")
    check(matched["parent"] == digest(original), "unrelated short-turn diagnostic")
    runs = {**original["arms"], "last7": matched}
    counts: dict[str, dict[str, dict[str, object]]] = {}
    cache = {}
    for name, data in runs.items():
        counts[name] = {}
        for phase in ("first", "repeat"):
            run = data[phase]
            key = digest(run["raw"])
            if key not in cache:
                cache[key] = dialogues(cases, run["raw"])
            actual = cache[key]
            check(not actual["missing"] and actual["n"] == 60, "unobserved decision")
            for row, record in zip(actual["rows"], run["groups"], strict=True):
                check(
                    row["key"] == record["key"]
                    and row["complete"] == record["complete"]
                    and row["paths"] == {k: v["correct"] for k, v in record["tests"].items()},
                    f"{name} {phase} {row['key']} changed on research host",
                )
            counts[name][phase] = dict(complete=actual["complete"], actions=key)
    return dict(routes=counts, outcomes=cache)


def regression():
    current = audit()
    six = historical()
    seven = scenes("hold")
    for name, cases in (("six", six), ("seven", seven)):
        oracle = dialogues(cases)
        check(oracle["complete"] == len(cases), name + " oracle")
        current[name + "_oracle"] = oracle
    old = load(CHAIN / "report.json.gz")["arms"]["specialized"]["first"]
    archived = dialogues(six, old["raw"])
    check(archived["complete"] == old["overall"]["complete"], "old results")
    current["six_archived"] = archived
    current["transfer"] = check_seven(seven)
    return current


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = regression()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(result["plans"], result["steps"])
    print(
        {
            k: (r["complete"], r["n"], r["missing"])
            for k, r in result.items()
            if k.startswith(("six_", "seven_"))
        }
    )
    print("paired routes", len(result["transfer"]["routes"]), "replay", digest(result))
