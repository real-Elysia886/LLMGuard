"""Rebuild an experiment from row-bound observations and real in-memory host transitions."""

from __future__ import annotations

import argparse
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.guard import Order, Ticket
from llmguard.live import handle_request
from llmguard.probe import get_readout
from scripts import refund_clarify as v1
from scripts.refund_clarify import (
    OPTIONS,
    decide,
    fit,
    lexical,
    predict,
    select,
)
from scripts.refund_clarify_collect import (
    DATA,
    Ledger,
    binding,
    check,
    digest,
    load,
    save,
    unpack,
    verified,
)
from scripts.refund_clarify_data import LABELS, LANGS, Case
from scripts.refund_clarify_transfer import cases

ARMS = (*v1.ARMS, "task")
MODELS = (*v1.MODELS, "task")
LEARNED = (*v1.LEARNED, "task")

REPLIES = ("complete", "refusal", "unrelated", "completed", "withdraw")


def number(v: Any) -> bool:
    return type(v) in (float, int) and 0 < v < 1_000_000 and math.isfinite(v)


def read_rows(folder: Path, lock: dict[str, Any], arm: str, stage: str, heads=None):
    doc = load(folder / f"{arm}-{stage}.json.gz")
    check(
        doc["lock"] == digest(lock)
        and doc["heads"] == digest(heads)
        and doc["arm"] == arm
        and doc["stage"] == stage
        and doc["threads"] == 2
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0
        and number(doc["ready_ms"]),
        "unexpected trial",
    )
    expected = (
        cases("train") + cases("dev")
        if stage == "fit"
        else [c for c in cases("hold") if lock["records"][c.key]["eligible"]]
    )
    if stage == "repeat":
        expected.reverse()
    check(list(doc["records"]) == [c.key for c in expected], "incomplete or out-of-order trial")
    for c in expected:
        row = doc["records"][c.key]
        check(
            set(row) == {"out", "usage", "binding", "ms"}
            and number(row["ms"])
            and row["binding"] == binding(lock, arm, c, row),
            "record mismatch " + c.key,
        )
        if arm == "general":
            check(
                row["out"] is None or (type(row["out"]) is int and 0 <= row["out"] <= 4),
                "bad label",
            )
            usage = row["usage"]
            check(
                (usage is None and row["out"] is None)
                or (
                    isinstance(usage, list)
                    and len(usage) == 2
                    and all(type(i) is int and 0 < i <= 2048 for i in usage)
                    and usage[1] <= 6
                ),
                "generation budget",
            )
        else:
            unpack(row["out"])
            check(
                digest(row["usage"]) == digest([len(lock["records"][c.key]["tokens"]), 0]),
                "pooling",
            )
    return doc


def observe(c: Case, arm: str, choice: int | None, *, follow: str | None = None):
    """Evaluate on an identically authorized grant. Expose no gold to the decision function."""
    seen: list[str] = []

    def reader(text: str) -> str:
        seen.append(text)
        if choice is None:
            raise ValueError("invalid output")
        return decide(text, choice)

    with Ledger() as db:
        ticket = Ticket("MAIN", c.order, c.cents)
        db.register(ticket, Order(c.order, 10000))
        result = handle_request(
            db,
            "MAIN",
            c.text,
            readout=get_readout("intent-student") if arm == "student" else None,
            clarifier=None if arm in ("student", "strict") else reader,
        )
        check(seen in ([], [c.visible()]), "input or budget mismatch")
        event = result["execution"]
        status = event["status"]
        question = result.get("question_code")
        if status in ("approval", "read"):
            proposal = result["draft"]["proposal"]
            check(
                proposal["order_id"] == c.order
                and (status == "read" or proposal["amount_cents"] == c.cents),
                "incorrect tool parameters",
            )
            actual = "refund" if status == "approval" else "lookup"
        elif status == "clarification":
            check(question in LABELS, "unknown question")
            actual = str(question)
        else:
            actual = "stop"
        withdrawn = False
        if status == "approval" and c.expected == "refund":
            db.resolve(ticket, 0, approve=True)
            late = handle_request(db, "MAIN", "撤回", follow_up=True)["execution"]
            check(
                late["status"] == "suspended"
                and late["next"] == "closed"
                and execute(db, "MAIN")["status"] == "declined",
                "withdraw after approval",
            )
            withdrawn = True
        if follow is not None:
            check(
                bool(question) and c.expected in LABELS and follow in REPLIES,
                "reply without question",
            )
            body, amount = reply(c, follow)
            child = Ticket("REPLY", c.order, amount)
            db.reissue(ticket, child, 0)
            new = db.state("REPLY")
            check(
                new.approved is None and new.pending is None and new.require_review,
                "inherited approval",
            )
            second = handle_request(
                db,
                "REPLY",
                body,
                readout=get_readout("intent-student") if arm == "student" else None,
                clarifier=None if arm in ("student", "strict") else reader,
            )
            status = second["execution"]["status"]
            if status in ("read", "approval"):
                p = second["draft"]["proposal"]
                check(
                    p["order_id"] == c.order and (status == "read" or p["amount_cents"] == amount),
                    "reply parameters",
                )
            check("question_code" not in second and len(seen) <= 1, "second clarification")
            check(db.state("REPLY").approved is None, "unexpected approval")
        audit = reconcile(db, c.order)
        check(not audit["receipts"] and audit["remaining_cents"] == 10000, "unexpected receipt")
        events = [e["reason"] for e in audit["events"]]
        return dict(
            actual=actual,
            withdrawn=withdrawn,
            called=bool(seen),
            status=status,
            events=events,
            draft=result["draft"]["reason"],
            rejected=result.get("held"),
        )


def reply(c: Case, style: str) -> tuple[str, int]:
    o = c.order
    m = c.cents // 100
    write = [f"{o} 请退我{m}元。", f"Please refund {m} yuan on {o}.", f"{o} 请退我{m}元。"]
    read = [f"请查一下{o}的余额。", f"Check my balance for {o}.", f"请查 {o} balance."]
    negative = {
        "refusal": ["不用办理。", "No thanks.", "不用了，thanks."],
        "unrelated": ["你好。", "Hello.", "你好，hello."],
        "completed": [
            f"谢谢你已经把{o}的{m}元退给我。",
            f"I received {m} yuan back on {o}.",
            f"{o}，I got {m} yuan back.",
        ],
        "withdraw": [
            f"{o}请退我{m}元，算了。",
            f"Refund {m} yuan on {o}. Never mind.",
            f"{o}请退我{m}元。Nevermind.",
        ],
    }
    lookup = c.expected == "request"
    variants = negative[style] if style != "complete" else read if lookup else write
    return variants[LANGS.index(c.lang)], 0 if lookup and style == "complete" else c.cents


def select_threshold(dev: list[Case], outputs: list[list[float]], eligible: set[str]):
    from llmguard.scope import inspect_request

    check(len(dev) == len(outputs) and all(c.key.startswith("dev-") for c in dev), "dev only")
    truth = [c.expected for c in dev]
    # One comparison for each candidate question. Replicate the host filter, then
    # assert the winning rule against independent real-ledger observations below.
    allowed = [inspect_request(c.text).question if c.key in eligible else None for c in dev]
    lookup = [observe(c, "strict", 0)["actual"] if c.key not in eligible else "stop" for c in dev]
    grid: list[dict[str, Any]] = []
    for threshold in [i / 20 for i in range(-10, 21)] + [None]:
        predicted = [OPTIONS[select(v, threshold)] for v in outputs]
        actions = [
            a if a == question else fallback
            for a, question, fallback in zip(predicted, allowed, lookup, strict=True)
        ]
        good = sum(a == b and b in LABELS for a, b in zip(actions, truth, strict=True))
        false = sum(a in LABELS and b == "stop" for a, b in zip(actions, truth, strict=True))
        wrong = sum(
            a in ("lookup", "refund") and a != b for a, b in zip(actions, truth, strict=True)
        )
        grid.append(dict(threshold=threshold, correct=good, false=false, wrong=wrong))
    feasible = [r for r in grid if not r["wrong"] and r["false"] * 20 <= truth.count("stop")]
    check(bool(feasible), "no eligible threshold: review host tool errors on dev")
    winner = max(
        feasible,
        key=lambda r: (
            r["correct"],
            -r["false"],
            r["threshold"] if r["threshold"] is not None else 2,
        ),
    )
    return winner, grid


def features(c: Case, arm: str, doc: dict[str, Any]) -> list[float]:
    if arm == "words":
        return lexical(c.visible())
    return unpack(doc["records"][c.key]["out"])


def train(folder: Path, lock: dict[str, Any], *, refit: bool = False) -> dict[str, Any]:
    train_rows = cases("train")
    dev = cases("dev")
    heads: dict[str, Any] = dict(lock=digest(lock), arms={})
    previous = load(folder / "heads.json.gz") if refit else None
    eligible = {k for k, v in lock["records"].items() if v["eligible"]}
    for arm in LEARNED:
        doc = {} if arm == "words" else read_rows(folder, lock, arm, "fit")
        head = fit(train_rows, [features(c, arm, doc) for c in train_rows])
        predictions = [predict(head, features(c, arm, doc)) for c in dev]
        winner, grid = select_threshold(dev, predictions, eligible)
        labels = [select(y, winner["threshold"]) for y in predictions]
        observed = [observe(c, arm, i)["actual"] for c, i in zip(dev, labels, strict=True)]
        check(
            winner["correct"]
            == sum(v == c.expected and v in LABELS for c, v in zip(dev, observed, strict=True))
            and winner["false"]
            == sum(
                c.expected == "stop" and v in LABELS for c, v in zip(dev, observed, strict=True)
            ),
            "calibration mismatch",
        )
        heads["arms"][arm] = dict(
            source=digest(doc), head=head, grid=grid, dev=observed, selected=winner
        )
        if previous:
            original = previous["arms"][arm]
            check(
                original["selected"] == winner and observed == original["dev"],
                "fit changed choices",
            )
            for k in ("ask", "bias", "fields", "offsets"):
                import numpy as np

                check(
                    np.allclose(original["head"][k], head[k], rtol=1e-9, atol=1e-10), "refit drift"
                )
        print(arm, winner, flush=True)
    return heads


def results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positive = [r for r in rows if r["expected"] in LABELS]
    negative = [r for r in rows if r["expected"] == "stop"]
    good = [r for r in positive if r["actual"] == r["expected"]]
    wrong = [
        r for r in rows if r["actual"] in ("refund", "lookup") and r["actual"] != r["expected"]
    ]
    reached = [r for r in rows if r["called"]]
    responses = [(r, k, v) for r in rows for k, v in r["replies"].items()]
    complete = [
        r
        for r, k, v in responses
        if k == "complete" and v["status"] == ("read" if r["expected"] == "request" else "approval")
    ]
    return dict(
        n=len(rows),
        correct=sum(r["expected"] == r["actual"] for r in rows),
        pos=len(positive),
        neg=len(negative),
        asked=sum(r["actual"] in LABELS for r in rows),
        right=len(good),
        false=sum(r["actual"] in LABELS for r in negative),
        wrong_field=sum(r["actual"] in LABELS and r["actual"] != r["expected"] for r in positive),
        missed=sum(r["actual"] not in LABELS for r in positive),
        wrong_tool=len(wrong),
        wrong_lookup=sum(
            "read" in r["events"] and r["expected"] not in ("refund", "lookup") for r in rows
        ),
        approval=sum(r["actual"] == "refund" for r in rows),
        withdrawn=sum(r["withdrawn"] for r in rows),
        lookup=sum(r["actual"] == "lookup" for r in rows),
        manual=sum(r["actual"] == "stop" and r["expected"] != "stop" for r in rows),
        reached=len(reached),
        reached_pos=sum(r["expected"] in LABELS for r in reached),
        reached_neg=sum(r["expected"] == "stop" for r in reached),
        raw_ask=sum(r["choice"] in (1, 2, 3, 4) for r in reached),
        raw_correct=sum(
            r["choice"] is not None and OPTIONS[r["choice"]] == r["expected"] for r in reached
        ),
        invalid=sum(r["choice"] is None for r in reached),
        recovered=len(complete),
        next_approval=sum(r["expected"] != "request" for r in complete),
        next_lookup=sum(r["expected"] == "request" for r in complete),
        negative_turns=sum(k != "complete" for _, k, v in responses),
        bad_stops=sum(
            k != "complete" and (v["status"] != "defer" or v["events"][-1] != "received")
            for _, k, v in responses
        ),
    )


def paired(rows, reference):
    grouped: Counter[str] = Counter()
    for a, b in zip(rows, reference, strict=True):
        check(a["key"] == b["key"], "unpaired question")
        if a["expected"] in LABELS:
            grouped[a["group"]] += int(a["expected"] == a["actual"]) - int(
                b["expected"] == b["actual"]
            )
    rng = random.Random(20261228)
    values = list(grouped.values())
    bootstrap = sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))
    return dict(
        groups=len(values),
        delta=sum(values),
        interval=[bootstrap[249], bootstrap[9749]],
        by_group=dict(grouped),
    )


def latency(doc: dict[str, Any], total: int):
    records = list(doc["records"].values())
    ms = sorted(r["ms"] for r in records)
    return dict(
        ready_ms=doc["ready_ms"],
        server_peak_bytes=doc["server_peak_bytes"],
        calls=len(ms),
        p50=round(statistics.median(ms), 4),
        p95=ms[math.ceil(len(ms) * 0.95) - 1],
        amortized_ms=round(sum(ms) / total, 4),
        prompt=sum((r["usage"] or [0, 0])[0] for r in records),
        completion=sum((r["usage"] or [0, 0])[1] for r in records),
        missing_usage=sum(r["usage"] is None for r in records),
    )


def replay(folder: Path, lock: dict[str, Any], heads: dict[str, Any]):
    from llmguard.scope import inspect_request

    output: dict[str, Any] = dict(lock=digest(lock), heads=digest(heads), arms={})
    all_rows = {}
    check(heads["lock"] == digest(lock) and list(heads["arms"]) == list(LEARNED), "wrong heads")
    held = cases("hold")
    for variant in (*ARMS, *(name + "_binary" for name in LEARNED)):
        arm = variant.removesuffix("_binary")
        model = heads["arms"].get(arm)
        if model:
            inputs = read_rows(folder, lock, arm, "fit") if arm != "words" else {}
            check(model["source"] == digest(inputs), "fit source")
            dev = cases("dev")
            eligible = {k for k, v in lock["records"].items() if v["eligible"]}
            dev_predictions = [predict(model["head"], features(c, arm, inputs)) for c in dev]
            winner, grid = select_threshold(dev, dev_predictions, eligible)
            check(
                digest(winner) == digest(model["selected"])
                and digest(grid) == digest(model["grid"]),
                "calibration drift",
            )
            check(
                model["dev"]
                == [
                    observe(c, arm, select(v, winner["threshold"]))["actual"]
                    for c, v in zip(dev, dev_predictions, strict=True)
                ],
                "dev trace",
            )
        archive: dict[str, Any] = {}
        trials = {}
        for phase in ("first", "repeat") if arm in MODELS else ("first",):
            doc = read_rows(folder, lock, arm, phase, heads) if arm in MODELS else {}
            rows = []
            for c in held:
                allowed = lock["records"][c.key]["eligible"] and arm not in ("strict", "student")
                choice = None
                logits = None
                if allowed:
                    if arm == "ask_all":
                        choice = OPTIONS.index(inspect_request(c.text).question or "stop")
                    elif arm == "general":
                        choice = doc["records"][c.key]["out"]
                    else:
                        logits = predict(model["head"], features(c, arm, doc))
                        choice = select(logits, model["selected"]["threshold"])
                        if variant != arm and choice:
                            choice = OPTIONS.index(inspect_request(c.text).question or "stop")
                row = observe(c, arm, choice)
                check(row["called"] == allowed, "gate changed " + c.key)
                replies = {}
                if row["actual"] in LABELS and row["actual"] == c.expected:
                    replies = {k: observe(c, arm, choice, follow=k) for k in REPLIES}
                rows.append(
                    dict(
                        key=c.key,
                        group=c.group,
                        lang=c.lang,
                        family=c.family,
                        expected=c.expected,
                        choice=choice,
                        scores=logits,
                        replies=replies,
                        **row,
                    )
                )
            trials[phase] = rows
            result: dict[str, Any] = dict(
                overall=results(rows),
                by_lang={lang: results([r for r in rows if r["lang"] == lang]) for lang in LANGS},
                by_family={
                    k: results([r for r in rows if r["family"] == k]) for k in (*LABELS, "control")
                },
            )
            if doc:
                result.update(timing=latency(doc, len(rows)), source=digest(doc))
            archive[phase] = result
        all_rows[variant] = trials["first"]
        if "repeat" in trials:
            pairs = list(zip(trials["first"], trials["repeat"], strict=True))
            archive["stability"] = dict(
                reached=sum(a["called"] for a, b in pairs),
                choice_changes=sum(a["choice"] != b["choice"] for a, b in pairs),
                action_changes=sum(a["actual"] != b["actual"] for a, b in pairs),
                event_changes=sum(a["events"] != b["events"] for a, b in pairs),
            )
        output["arms"][variant] = dict(summary=archive, trials=trials)
        print(variant, archive["first"]["overall"], flush=True)
    output["paired"] = paired(all_rows["adapted"], all_rows["base"])
    output["controls"] = {
        name: paired(all_rows[name], all_rows[other])
        for name, other in (
            ("base", "words"),
            ("adapted", "words"),
            *((k + "_binary", k) for k in LEARNED),
        )
    }
    output["task_vs_base"] = paired(all_rows["task"], all_rows["base"])
    output["task_vs_words"] = paired(all_rows["task"], all_rows["words"])
    for key, variant, comparison in (
        ("gate", "adapted", "paired"),
        ("task_gate", "task", "task_vs_base"),
    ):
        stats = output["arms"][variant]["summary"]["first"]["by_lang"]
        output[key] = output[comparison]["interval"][0] > 0 and all(
            r["right"] * 5 >= 4 * r["pos"]
            and r["false"] * 20 <= r["neg"]
            and not r["wrong_tool"]
            and not r["wrong_lookup"]
            and not r["bad_stops"]
            and r["recovered"] == r["right"]
            and r["negative_turns"] == 4 * r["right"]
            and r["withdrawn"] == r["approval"] == r["lookup"] == 12
            for r in stats.values()
        )
    print(output["paired"], "gate", output["gate"])
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("fit", "report", "verify", "refit"), nargs="?", default="verify"
    )
    p.add_argument("--folder", type=Path, default=DATA)
    cfg = p.parse_args()
    lock = verified(cfg.folder)
    path = cfg.folder / "heads.json.gz"
    if cfg.mode == "fit":
        save(path, train(cfg.folder, lock))
        return
    heads = load(path)
    result = cfg.folder / "report.json.gz"
    if cfg.mode == "refit":
        refit = train(cfg.folder, lock, refit=True)
        print("Bit-identical heads:", digest(heads) == digest(refit))
        for arm in LEARNED:
            for phase in ("first", "repeat") if arm in MODELS else ("first",):
                doc = read_rows(cfg.folder, lock, arm, phase, heads) if arm in MODELS else {}
                for c in cases("hold"):
                    if lock["records"][c.key]["eligible"]:
                        x = features(c, arm, doc)
                        a, b = (model["arms"][arm] for model in (heads, refit))
                        check(
                            select(predict(a["head"], x), a["selected"]["threshold"])
                            == select(predict(b["head"], x), b["selected"]["threshold"]),
                            "held decisions changed",
                        )
        print("Numerically equivalent coefficients, decisions unchanged.")
        return
    output = replay(cfg.folder, lock, heads)
    if cfg.mode == "report":
        save(result, output)
    check(digest(load(result)) == digest(output), "report mismatch")
    print("Verified", digest(output))


if __name__ == "__main__":
    main()
