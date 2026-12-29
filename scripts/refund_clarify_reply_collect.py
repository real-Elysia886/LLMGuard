"""Freeze short-reply inputs and collect single-instance CPU observations."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llmguard.amount_reply import AmountQuestion
from llmguard.guard import Order, Ticket
from llmguard.providers import ProviderError, SingleCall
from llmguard.runtime import inference
from llmguard.serde import parse
from llmguard.session import Ledger
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify import decide
from scripts.refund_clarify_7b import PARTS, WEIGHTS
from scripts.refund_clarify_collect import (
    DATA,
    PATHS,
    ROOT,
    SERVER,
    check,
    digest,
    load,
    pack,
    save,
    unpack,
    verified,
)
from scripts.refund_clarify_data import DOMAINS as PRIOR
from scripts.refund_clarify_demo import HEADS
from scripts.refund_clarify_eval import number
from scripts.refund_clarify_reply_data import DOMAINS, branches
from scripts.refund_clarify_reply_train import OUT, binding
from scripts.refund_clarify_roles import DOMAINS as ROLES
from scripts.refund_clarify_transfer import BUSINESSES
from scripts.refund_eval import read
from scripts.refund_gguf import MODEL, limit_threads
from scripts.refund_q8 import vector

FOLDER = ROOT / "evidence/clarify-reply"
ARMS = ("base", "reply", "general7")
SYSTEM = """A refund agent asked the customer how much they want back on a known order.
Read the final customer answer in context. [sum] is an amount and [id] an order.
Return 1 if this is their chosen refund amount now, including a bare answer.
Return 0 if this is a price, cost, other figure, hesitation, cancellation or unclear.
Only suggest asking for confirmation. Return one digit."""
FORMAT = {"type": "integer", "enum": [0, 1]}
FILES = (
    "llmguard/amount_reply.py",
    "llmguard/next_host.py",
    "llmguard/source_guard.py",
    "scripts/refund_clarify_reply_data.py",
    "scripts/refund_clarify_reply_train.py",
    "scripts/refund_clarify_reply_collect.py",
    "scripts/refund_clarify_reply_eval.py",
    "scripts/refund_clarify_roles_eval.py",
    "scripts/refund_clarify_demo.py",
    "scripts/refund_clarify_7b.py",
)


def can_ask(c) -> bool:
    with Ledger() as db:
        db.register(Ticket("MAIN", c.order, c.cents), Order(c.order, 10000))

        def ask(text):
            check(text == c.opening, "masked first turn")
            return decide(text, 1)

        question = AmountQuestion.open(db, "MAIN", c.first, ask)
        check(not db.counts()[1], "unexpected receipt")
        return question is not None


def inventory():
    parent = verified(DATA)
    check(digest(load(DATA / "heads.json.gz")) == HEADS, "opening model")
    prior = [*BUSINESSES, *(d for split in (*PRIOR.values(), *ROLES.values()) for d in split)]
    seen = {s.casefold() for pair in prior for s in pair}
    records: dict[str, Any] = {}
    inputs = set()
    for part, n in (("train", 192), ("dev", 96), ("hold", 288)):
        for pair in DOMAINS[part]:
            for name in pair:
                check(name.casefold() not in seen, "reused domain")
                seen.add(name.casefold())
        cases = branches(part)
        check(len(cases) == n, "wrong partition size")
        for c in cases:
            text = c.visible()
            if part == "hold" and c.kind == "bare" and can_ask(c):
                records[c.key + "-first"] = dict(
                    part="open", raw=digest(c.first), masked=digest(c.opening)
                )
            check((text is None) == (c.kind in ("cancel", "mismatch")), "scope changed")
            if text:
                check(
                    text.casefold() not in inputs
                    and not any(d.isdigit() for d in text)
                    and text.count("[id]") == text.count("[sum]") == 1,
                    "duplicate or unmasked input",
                )
                inputs.add(text.casefold())
            check(c.key not in records, "duplicate key")
            records[c.key] = dict(
                part=part, raw=digest(asdict(c)), masked=digest(text) if text else None
            )
    check(len(inputs) == 432 and len(records) == 610, "unexpected branch budget")
    return dict(
        parent=digest(parent),
        heads=HEADS,
        files={p: sha(ROOT / p) for p in FILES},
        runtime=parent["runtime"],
        tokenizer=parent["tokens"],
        threads=2,
        system=SYSTEM,
        schema=FORMAT,
        models=dict(
            base=parent["models"]["base"], task=parent["models"]["task"], general7=digest(PARTS)
        ),
        records=records,
    )


def batches(stage: str):
    check(stage in ("open", "fit", "first", "repeat"), "invalid stage")
    result = []
    if stage == "open":
        result = [
            (c.key + "-first", c.opening)
            for c in branches("hold")
            if c.kind == "bare" and can_ask(c)
        ]
    else:
        for part in ("train", "dev") if stage == "fit" else ("hold",):
            for c in branches(part):
                if (text := c.visible()) is not None:
                    result.append((c.key, text))
    return result[::-1] if stage == "repeat" else result


def check_lock(lock):
    clean = inventory()
    train, build = lock["training"], lock["build"]
    check(
        all(train[k] == v for k, v in binding().items())
        and train["revision"] == build["base"]
        and train["adapter"] == build["adapter"]
        and build["merged_projections"] == 8
        and [
            train[k]
            for k in (
                "train",
                "positive",
                "rank",
                "first_layer",
                "trainable",
                "seed",
                "batch",
                "lr",
                "epochs",
            )
        ]
        == [144, 72, 4, 24, 81920, 411, 8, 0.001, 4]
        and len(train["loss"]) == 4,
        "training mismatch",
    )
    clean.update(training=train, build=build)
    clean["models"]["reply"] = build["gguf"]
    check(len(set(clean["models"].values())) == 4, "model alias")
    for k, r in clean["records"].items():
        if r["masked"]:
            ids = lock["records"][k]["ids"]
            check(
                1 <= len(ids) <= 128
                and ids[-1] == 151643
                and all(type(n) is int and 0 <= n < 151669 for n in ids),
                "pooling",
            )
            r["ids"] = ids
    check(digest(clean) == digest(lock), "input drift")


def freeze(folder: Path, model: Path):
    from tokenizers import Tokenizer

    lock = inventory()
    check(sha(BASE / "tokenizer.json") == lock["tokenizer"], "tokenizer")
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    check(tokenizer.truncation is None and tokenizer.padding is None, "tokenizer config")
    lock.update(training=read(model / "training.json"), build=read(model / "cpu/build.json"))
    lock["models"]["reply"] = sha(model / "cpu" / MODEL)
    for phase in ("open", "fit", "first"):
        for k, text in batches(phase):
            record = lock["records"][k]
            check(digest(text) == record["masked"], "wrong visible input")
            record["ids"] = tokenizer.encode(text).ids
    check_lock(lock)
    save(folder / "lock.json.gz", lock)
    print("frozen", digest(lock))


def signature(lock, stage, arm, heads):
    check(
        (stage == "fit" and arm in ("base", "reply") and heads is None)
        or (
            stage in ("open", "first", "repeat")
            and heads
            and heads["lock"] == digest(lock)
            and (arm == "task" if stage == "open" else arm in ARMS)
        ),
        "invalid phase or reader",
    )
    return digest([digest(lock), arm, stage, digest(heads)])


def validate(doc, lock, stage, arm, heads=None):
    run = signature(lock, stage, arm, heads)
    check(
        doc["id"] == run
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0
        and number(doc["ready_ms"]),
        "wrong trial",
    )
    check(list(doc["records"]) == [k for k, _ in batches(stage)], "wrong sequence")
    for key, row in doc["records"].items():
        record = lock["records"][key]
        data = {k: row[k] for k in ("out", "usage", "ms")}
        check(
            row == dict(**data, binding=digest([run, key, record, data])) and number(row["ms"]),
            "row drift",
        )
        u = row["usage"]
        if arm == "general7":
            opt = row["out"]
            check(opt is None or (type(opt) is int and opt in (0, 1)), "invalid choice")
            check(
                (opt is None and u is None)
                or (
                    type(u) is list
                    and len(u) == 2
                    and all(type(i) is int and 0 < i <= 2048 for i in u)
                    and u[1] <= 6
                ),
                "usage mismatch",
            )
        else:
            unpack(row["out"])
            check(digest(u) == digest([len(record["ids"]), 0]), "usage mismatch")


def binary(model, text):
    meter = SingleCall(model)
    try:
        opt = parse(meter.generate(text, system=SYSTEM, schema=FORMAT, max_tokens=6))
        check(type(opt) is int and opt in (0, 1), "invalid digit")
    except (ValueError, ProviderError):
        opt = None
    return opt, meter.usage


def collect(folder, model, stage, arm):
    import psutil
    from tokenizers import Tokenizer

    limit_threads()
    dest = folder / f"{arm}-{stage}.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    lock = load(folder / "lock.json.gz")
    check_lock(lock)
    heads = None if stage == "fit" else load(folder / "heads.json.gz")
    run = signature(lock, stage, arm, heads)
    check(
        sha(SERVER) == lock["runtime"] and sha(BASE / "tokenizer.json") == lock["tokenizer"],
        "runtime",
    )
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    general = arm == "general7"
    if general:
        check(all(sha(WEIGHTS / name) == value for name, value in PARTS.items()), "shard")
        path = WEIGHTS / next(iter(PARTS))
    else:
        path = model / "cpu" / MODEL if arm == "reply" else PATHS[arm]
        check(sha(path) == lock["models"][arm], "weights")
    client = psutil.Process()
    before = set(client.children())
    records = {}
    peak = 0
    batch = batches(stage)
    started = time.perf_counter()
    with inference(SERVER, path, threads=2, pooling=None if general else "last") as service:
        ready = round(1000 * (time.perf_counter() - started), 3)
        if general:
            check(binary(service, "hello")[0] is not None, "warmup")
        else:
            vector(service, [9707, 151643])
        (server,) = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for i, (key, text) in enumerate(batch, 1):
            record = lock["records"][key]
            ids = record["ids"]
            check(digest(text) == record["masked"] and tokenizer.encode(text).ids == ids, "input")
            started = time.perf_counter()
            if general:
                out, usage = binary(service, text)
            else:
                out, usage = pack(vector(service, ids)), [len(ids), 0]
            row = dict(out=out, usage=usage, ms=round(1000 * (time.perf_counter() - started), 4))
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[key] = dict(**row, binding=digest([run, key, record, row]))
            if i % 54 == 0:
                print(arm, stage, i, len(batch), flush=True)
    doc = dict(id=run, ready_ms=ready, server_peak_bytes=peak, records=records)
    check(all(sha(ROOT / p) == v for p, v in lock["files"].items()), "source changed during run")
    validate(doc, lock, stage, arm, heads)
    save(dest, doc)
    print(arm, stage, len(records), digest(doc), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "fit", "open", "first", "repeat"))
    p.add_argument("--arm", choices=(*ARMS, "task"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--model", type=Path, default=OUT)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze(args.folder, args.model)
    elif args.arm:
        collect(args.folder, args.model, args.stage, args.arm)
    else:
        p.error("missing --arm")
