"""Collect frozen, untuned dialogue probes. No ledger, label or grant reaches the model."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llmguard.providers import ProviderError, SingleCall
from llmguard.runtime import inference
from llmguard.serde import parse
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify_7b import PARTS, WEIGHTS
from scripts.refund_clarify_chain import START, inputs, scenes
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
)
from scripts.refund_clarify_eval import number
from scripts.refund_clarify_reply_collect import FOLDER as REPLY
from scripts.refund_clarify_reply_collect import FORMAT, SYSTEM, check_lock
from scripts.refund_clarify_reply_train import OUT
from scripts.refund_gguf import MODEL, limit_threads
from scripts.refund_q8 import vector

FOLDER = ROOT / "evidence/clarify-chain"
ASK = """The current customer mentions a refund on [id] without an amount.
Return 1 only if they are asking for a refund now and should be asked how much.
Return 0 for a note, policy, past event, other speaker, withdrawal, or uncertainty.
The message may be Chinese, English or both. Return one digit."""
READERS = ("base", "task", "reply", "general7")
PHASES = ("first", "repeat")


def opening(key):
    return key.rsplit("-", 1)[1] in START


def models():
    return [load(p / "heads.json.gz") for p in (DATA, REPLY)]


def inventory():
    prior = load(REPLY / "lock.json.gz")
    check_lock(prior)
    ask, reply = models()
    check(digest(ask) == prior["heads"] and reply["lock"] == digest(prior), "parent head")
    files = [
        "docs/refund-clarify-chain-plan.md",
        *(f"scripts/refund_clarify_chain{suffix}.py" for suffix in ("", "_collect", "_eval")),
        "scripts/refund_clarify_reference.py",
    ]
    return dict(
        parent=digest(prior),
        heads=[digest(ask), digest(reply)],
        runtime=prior["runtime"],
        tokenizer=prior["tokenizer"],
        weights=prior["models"],
        shards=PARTS,
        threads=2,
        prompts=[ASK, SYSTEM],
        schema=FORMAT,
        max_tokens=6,
        files={path: sha(ROOT / path) for path in files},
        scenes=digest([asdict(c) for c in scenes()]),
        rows={key: digest(s) for key, s in inputs().items()},
    )


def verify_lock(lock):
    check(
        set(lock) == {"spec", "ids"} and digest(lock["spec"]) == digest(inventory()),
        "protocol changed",
    )
    check(list(lock["ids"]) == list(inputs()), "input keys")
    for ids in lock["ids"].values():
        check(
            1 <= len(ids) <= 128
            and ids[-1] == 151643
            and all(type(i) is int and 0 <= i < 151669 for i in ids),
            "tokens",
        )


def freeze(folder):
    from tokenizers import Tokenizer

    spec = inventory()
    check(sha(BASE / "tokenizer.json") == spec["tokenizer"], "tokenizer")
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    check(tok.truncation is None and tok.padding is None, "tokenizer config")
    lock = dict(spec=spec, ids={k: tok.encode(text).ids for k, text in inputs().items()})
    verify_lock(lock)
    save(folder / "lock.json.gz", lock)
    print("Frozen", digest(lock))


def batch(arm, phase, rows):
    check(arm in READERS and phase in PHASES, "unknown run")
    keys = [k for k in rows if arm in ("base", "general7") or opening(k) == (arm == "task")]
    return keys if phase == "first" else keys[::-1]


def validate(doc, lock, arm, phase):
    identity = digest([digest(lock), arm, phase])
    check(
        doc["id"] == identity
        and number(doc["ready_ms"])
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0,
        "capture",
    )
    check(list(doc["records"]) == batch(arm, phase, lock["ids"]), "row order")
    for k, r in doc["records"].items():
        data = {f: r[f] for f in ("out", "ms", "usage")}
        check(
            number(r["ms"])
            and r == dict(**data, binding=digest([identity, k, lock["spec"]["rows"][k], data])),
            "row binding",
        )
        out, u = r["out"], r["usage"]
        if arm == "general7":
            check(out is None or type(out) is int and out in (0, 1), "general choice")
            check(
                out is None
                and u is None
                or (
                    type(u) is list
                    and len(u) == 2
                    and all(type(n) is int and 0 < n <= 2048 for n in u)
                    and u[1] <= 6
                ),
                "tokens",
            )
        else:
            unpack(out)
            check(digest(u) == digest([len(lock["ids"][k]), 0]), "usage")


def binary(service, text, first):
    meter = SingleCall(service)
    try:
        out = parse(
            meter.generate(text, system=ASK if first else SYSTEM, schema=FORMAT, max_tokens=6)
        )
        check(type(out) is int and out in (0, 1), "response")
    except (ValueError, ProviderError):
        out = None
    return out, meter.usage


def collect(folder, arm, phase):
    import psutil
    from tokenizers import Tokenizer

    limit_threads()
    dest = folder / f"{arm}-{phase}.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    lock = load(folder / "lock.json.gz")
    verify_lock(lock)
    identity = digest([digest(lock), arm, phase])
    spec = lock["spec"]
    check(
        sha(BASE / "tokenizer.json") == spec["tokenizer"] and sha(SERVER) == spec["runtime"],
        "runtime",
    )
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    general = arm == "general7"
    if general:
        check(all(sha(WEIGHTS / name) == value for name, value in PARTS.items()), "shard")
        path = WEIGHTS / next(iter(PARTS))
    else:
        path = OUT / "cpu" / MODEL if arm == "reply" else PATHS[arm]
        check(sha(path) == spec["weights"][arm], "weights")
    rows = inputs()
    keys = batch(arm, phase, rows)
    client = psutil.Process()
    before = set(client.children())
    records: dict[str, Any] = {}
    peak = 0
    start = time.perf_counter()
    with inference(SERVER, path, threads=2, pooling=None if general else "last") as service:
        ready = round(1000 * (time.perf_counter() - start), 3)
        if general:
            check(binary(service, "hello", True)[0] is not None, "warmup")
        else:
            vector(service, [9707, 151643])
        (server,) = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for i, k in enumerate(keys, 1):
            text = rows[k]
            ids = lock["ids"][k]
            check(tok.encode(text).ids == ids and digest(text) == spec["rows"][k], "input mismatch")
            start = time.perf_counter()
            if general:
                out, usage = binary(service, text, opening(k))
            else:
                out, usage = pack(vector(service, ids)), [len(ids), 0]
            row = dict(out=out, usage=usage, ms=round(1000 * (time.perf_counter() - start), 4))
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[k] = dict(**row, binding=digest([identity, k, spec["rows"][k], row]))
            if i % 36 == 0:
                print(arm, phase, i, len(keys), flush=True)
    doc = dict(id=identity, ready_ms=ready, server_peak_bytes=peak, records=records)
    verify_lock(lock)
    validate(doc, lock, arm, phase)
    save(dest, doc)
    print(arm, phase, len(records), digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", *PHASES))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--arm", choices=READERS)
    args = p.parse_args()
    if args.phase == "freeze":
        freeze(args.folder)
    elif args.arm:
        collect(args.folder, args.arm, args.phase)
    else:
        p.error("missing arm")
