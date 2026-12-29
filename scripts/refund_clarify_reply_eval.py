"""Offline short-answer study. Separate model advice from simulated customer confirmation."""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from llmguard.agent import execute
from llmguard.amount_reply import AmountQuestion
from llmguard.audit import reconcile
from llmguard.guard import Order, Ticket
from llmguard.next_host import handle_request
from llmguard.session import Ledger
from scripts.refund_clarify import decide, lexical
from scripts.refund_clarify_collect import DATA, check, digest, load, save, unpack
from scripts.refund_clarify_data import LANGS
from scripts.refund_clarify_eval import latency
from scripts.refund_clarify_reply_collect import ARMS, FOLDER, check_lock, validate
from scripts.refund_clarify_reply_data import KINDS, Branch, branches
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_student import ridge

LEARNED = ("words", "base", "reply")
ALL = ("stop", "literal", *LEARNED, "general7")


def choose(dev, scores):
    check(
        len(dev) == len(scores) == 72 and all(c.group.startswith("dev-") for c in dev), "dev only"
    )
    n = Counter(c.lang for c in dev if not c.positive)
    check(n == dict.fromkeys(LANGS, 12), "missing calibration negatives")
    grid: list[dict[str, Any]] = []
    for threshold in [i / 20 for i in range(-10, 21)] + [None]:
        picked = [
            c for c, s in zip(dev, scores, strict=True) if threshold is not None and s >= threshold
        ]
        errors = Counter(c.lang for c in picked if not c.positive)
        grid.append(
            dict(
                threshold=threshold,
                right=sum(c.positive for c in picked),
                false={k: errors[k] for k in LANGS},
                feasible=all(errors[k] * 20 <= n[k] for k in LANGS),
            )
        )
    best = max(
        (g for g in grid if g["feasible"]),
        key=lambda g: (
            g["right"],
            -sum(g["false"].values()),
            2 if g["threshold"] is None else g["threshold"],
        ),
    )
    return best, grid


def features(c, doc):
    return unpack(doc["records"][c.key]["out"]) if doc else lexical(c.visible())


def learn(folder, lock, previous=None):
    train, dev = ([c for c in branches(part) if c.visible()] for part in ("train", "dev"))
    check(
        len(train) == 144 and all(lock["records"][c.key]["part"] == "train" for c in train),
        "fit rows",
    )
    result: dict[str, Any] = dict(lock=digest(lock), arms={})
    for arm in LEARNED:
        doc = {}
        if arm != "words":
            doc = load(folder / f"{arm}-fit.json.gz")
            validate(doc, lock, "fit", arm)
        if previous is None:
            import numpy as np

            w, b = ridge(
                np.asarray([features(c, doc) for c in train], dtype=np.float64),
                np.asarray([1 if c.positive else -1 for c in train], dtype=np.float64),
            )
            head = dict(ask=w.tolist(), bias=float(b))
        else:
            head = previous["arms"][arm]["head"]
        selected, grid = choose(dev, [logit(head, features(c, doc)) for c in dev])
        result["arms"][arm] = dict(head=head, selected=selected, grid=grid, source=digest(doc))
        print("calibration", arm, selected, flush=True)
    return result


def predict(model, x):
    threshold = model["selected"]["threshold"]
    score = logit(model["head"], x)
    return threshold is not None and score >= threshold, score


def register(db, c):
    ticket = Ticket("MAIN", c.order, c.cents)
    db.register(ticket, Order(c.order, 10000))
    return ticket


def audit(db, c):
    record = reconcile(db, c.order)
    check(
        not record["receipts"] and record["remaining_cents"] == 10000, "unexpected money movement"
    )
    return [e["reason"] for e in record["events"]]


def first_turn(c, doc, head):
    key = c.key + "-first"
    seen: list[float] = []

    def ask(text):
        check(text == c.opening and not seen, "opening budget")
        decision, score = predict(head, unpack(doc["records"][key]["out"]))
        seen.append(score)
        return decide(text, int(decision))

    with Ledger() as db:
        register(db, c)
        q = AmountQuestion.open(db, "MAIN", c.first, ask)
        events = audit(db, c)
        check(
            bool(seen) == (key in doc["records"])
            and events == (["received", "clarification"] if q else ["received"]),
            "opening state",
        )
        return dict(
            called=bool(seen), score=seen[0] if seen else None, asked=bool(q), events=events
        )


def observe(c: Branch, choice: bool | None, *, withdraw: bool = False, upstream: bool = False):
    """All arms see an actual waiting form. Count wrong confirmations even on stops."""
    calls: list[bool] = []

    def read(text):
        check(text == c.visible() and not calls, "reply budget")
        calls.append(True)
        if choice is None:
            raise ValueError("invalid output")
        return choice

    with Ledger() as db:
        ticket = register(db, c)
        if upstream:
            # Reuse the positive first-turn decision only for its exact masked input.
            def ask(text):
                check(text == c.opening, "opening replay drift")
                return decide(text, 1)

            question = AmountQuestion.open(db, "MAIN", c.first, ask)
            if question is None:
                raise ValueError("lost opening")
        else:
            # Missed openings still contribute to the conditional comparison.
            db.receive("MAIN")
            db.ask(ticket, "amount")
            question = AmountQuestion(ticket, c.opening, db.stamp(c.order))
        result = question.review(db, c.reply, read)
        events = audit(db, c)
        check(result.called == bool(calls) == (c.visible() is not None), "scope drift")
        check(
            events
            == (
                ["received", "clarification"]
                if result.confirm
                else ["received", "clarification", "declined"]
            ),
            "unexpected tool",
        )
        check(
            db.recovery("MAIN")["next"] == ("reissue" if result.confirm else "closed"), "form state"
        )
        outcome = "stop"
        if result.confirm:
            if withdraw:
                late = handle_request(db, "MAIN", "撤回申请。", follow_up=True)
                check(late["execution"]["next"] == "closed", "withdrawal did not retire form")
                try:
                    db.reissue(ticket, Ticket("REPLY", c.order, c.cents), 0)
                except ValueError:
                    outcome = "closed"
                else:
                    raise ValueError("cancelled form could still issue")
            else:
                # A separate synthetic third message, including for false suggestions.
                # The binary model never supplies the order, the grant or the literal.
                child = Ticket("REPLY", c.order, c.cents)
                db.reissue(ticket, child, 0)
                text = (
                    f"Please refund {c.cents // 100} yuan on {c.order}."
                    if c.lang == "en"
                    else f"{c.order} 请退我{c.cents // 100}元。"
                )
                out = handle_request(db, "REPLY", text)
                outcome = out["execution"]["status"]
                check(
                    outcome == "approval"
                    and out["draft"]["proposal"]
                    == dict(tool="refund", order_id=c.order, amount_cents=c.cents)
                    and db.state("REPLY").approved is None,
                    "wrong proposal",
                )
        return dict(
            confirm=result.confirm,
            reason=result.reason,
            candidate=result.called,
            before=events,
            outcome=outcome,
            events=audit(db, c),
        )


def controls(c):
    output = {}
    for op, text in {
        "query": f"Check the balance of {c.order}.",
        "withdraw": f"{c.order} 请退我{c.cents // 100}元。",
        "other": "请查一下XX9999的余额。",
    }.items():
        with Ledger() as db:
            ticket = register(db, c)
            out = handle_request(db, "MAIN", text)
            check(
                out["execution"]["status"]
                == dict(query="read", withdraw="approval", other="defer")[op],
                "tool routing",
            )
            if op == "query":
                check(
                    out["draft"]["proposal"] == dict(tool="lookup", order_id=c.order),
                    "lookup parameters",
                )
            if op == "withdraw":
                db.resolve(ticket, 0, approve=True)
                late = handle_request(db, "MAIN", "算了。", follow_up=True)["execution"]
                check(
                    late["status"] == "suspended" and execute(db, "MAIN")["status"] == "declined",
                    "late tool",
                )
            output[op] = audit(db, c)
            if op == "other":
                check(output[op] == ["received"], "wrong lookup")
    return output


def stats(rows):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"] and r["candidate"]]
    return dict(
        n=len(rows),
        candidates=sum(r["candidate"] for r in rows),
        calls=sum(r["model_called"] for r in rows),
        positive=len(pos),
        negative_candidates=len(neg),
        right=sum(r["confirm"] for r in pos),
        missed=sum(not r["confirm"] for r in pos),
        false=sum(r["confirm"] for r in neg),
        invalid=sum(r["reason"] == "invalid" for r in rows),
        correct=sum(r["confirm"] == r["positive"] for r in rows),
        opening_reached=sum(r["asked"] for r in rows),
        joint_calls=sum(r["asked"] and r["model_called"] for r in rows),
        joint_false=sum(r["asked"] and r["confirm"] for r in neg),
        end_to_end=sum(r["asked"] and r["confirm"] == r["positive"] for r in rows),
        reached_review=sum(
            r["asked"] and r["positive"] and r["outcome"] == "approval" for r in rows
        ),
        simulated_review=sum(r["outcome"] == "approval" for r in rows),
        simulated_cancel=sum(r["cancel"] is not None for r in rows),
        unexpected_tools=sum("read" in r["before"] or "approval" in r["before"] for r in rows),
    )


def paired(trial, base):
    scores: Counter[str] = Counter()
    for a, b in zip(trial, base, strict=True):
        check(a["key"] == b["key"], "misaligned branches")
        if a["positive"]:
            scores[a["group"]] += int(a["confirm"]) - int(b["confirm"])
    check(len(scores) == 12, "incomplete pair")
    rng = random.Random(20261228)
    values = list(scores.values())
    boot = sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))
    return dict(delta=sum(values), interval=[boot[249], boot[9749]], groups=dict(scores))


def passes(trial, comparison):
    rates = trial["first"]["by_lang"]
    return (
        comparison["interval"][0] > 0
        and set(rates) == set(LANGS)
        and all(
            s["positive"] == s["negative_candidates"] == 36
            and s["right"] * 5 >= s["positive"] * 4
            and s["false"] * 20 <= s["negative_candidates"]
            for s in rates.values()
        )
        and all(
            trial[phase]["overall"]["invalid"] == trial[phase]["overall"]["unexpected_tools"] == 0
            for phase in ("first", "repeat")
        )
        and not any(trial["changes"].values())
    )


def evaluate(folder, lock, heads):
    check(digest(learn(folder, lock, heads)) == digest(heads), "calibration drift")
    opening = load(folder / "task-open.json.gz")
    validate(opening, lock, "open", "task", heads)
    task = load(DATA / "heads.json.gz")["arms"]["task"]
    held = branches("hold")
    groups = [c for c in held if c.kind == "bare"]
    starts = {c.key: first_turn(c, opening, task) for c in groups}
    out: dict[str, Any] = dict(
        lock=digest(lock),
        heads=digest(heads),
        opening=starts,
        first_timing=latency(opening, len(groups)),
        first_source=digest(opening),
        controls={c.key: controls(c) for c in groups},
        arms={},
    )
    print("opening", sum(r["asked"] for r in starts.values()), len(groups), flush=True)
    cache = {}
    for arm in ALL:
        trials = {}
        for phase in ("first", "repeat") if arm in ARMS else ("first",):
            doc = {}
            if arm in ARMS:
                doc = load(folder / f"{arm}-{phase}.json.gz")
                validate(doc, lock, phase, arm, heads)
            rows = []
            for c in held:
                choice = score = None
                if c.visible() is not None:
                    if arm in LEARNED:
                        choice, score = predict(heads["arms"][arm], features(c, doc))
                    elif arm == "general7":
                        opt = doc["records"][c.key]["out"]
                        choice = None if opt is None else bool(opt)
                    elif arm == "literal":
                        choice = bool(
                            re.fullmatch(
                                r"\s*\d+(?:\.\d{1,2})?\s*(?:元|块|yuan)[。.!！]?\s*", c.reply, re.I
                            )
                        )
                    else:
                        choice = False
                upstream = starts[f"{c.group}-{c.lang}-bare"]["asked"]
                key = (c.key, choice)
                if key not in cache:
                    record = observe(c, choice, upstream=upstream)
                    cancel = (
                        observe(c, choice, withdraw=True, upstream=upstream)["events"]
                        if record["confirm"]
                        else None
                    )
                    cache[key] = dict(**record, cancel=cancel)
                result = cache[key]
                rows.append(
                    dict(
                        key=c.key,
                        group=c.group,
                        lang=c.lang,
                        kind=c.kind,
                        positive=c.positive,
                        asked=upstream,
                        score=score,
                        choice=choice,
                        model_called=result["candidate"] and arm not in ("stop", "literal"),
                        **result,
                    )
                )
            summary = stats(rows)
            trials[phase] = dict(
                overall=summary,
                rows=rows,
                source=digest(doc),
                timing=latency(doc, len(held)) if doc else None,
                by_lang={k: stats([r for r in rows if r["lang"] == k]) for k in LANGS},
                by_kind={k: stats([r for r in rows if r["kind"] == k]) for k in KINDS},
            )
            print(arm, phase, summary, flush=True)
        if "repeat" in trials:
            a, b = (trials[k]["rows"] for k in ("first", "repeat"))
            trials["changes"] = {
                name: sum(r[name] != s[name] for r, s in zip(a, b, strict=True))
                for name in ("choice", "confirm", "events", "cancel")
            }
        out["arms"][arm] = trials
    a = out["arms"]
    out["comparison"] = paired(a["reply"]["first"]["rows"], a["base"]["first"]["rows"])
    out["gate"] = passes(a["reply"], out["comparison"])
    print(out["comparison"], "gate", out["gate"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("fit", "refit", "report", "verify"), default="verify", nargs="?"
    )
    p.add_argument("--folder", type=Path, default=FOLDER)
    args = p.parse_args()
    folder = args.folder
    lock = load(folder / "lock.json.gz")
    check_lock(lock)
    path = folder / "heads.json.gz"
    if args.mode == "fit":
        save(path, learn(folder, lock))
        return
    heads = load(path)
    if args.mode == "refit":
        import numpy as np

        again = learn(folder, lock)
        for k, old in heads["arms"].items():
            new = again["arms"][k]
            check(new["grid"] == old["grid"] and new["selected"] == old["selected"], "cut drift")
            for name in ("ask", "bias"):
                check(
                    np.allclose(old["head"][name], new["head"][name], rtol=1e-9, atol=1e-10),
                    "fit drift",
                )
        print("Verified refit")
        return
    report = evaluate(folder, lock, heads)
    target = folder / "report.json.gz"
    if args.mode == "report":
        save(target, report)
    check(digest(load(target)) == digest(report), "report drift")


if __name__ == "__main__":
    main()
