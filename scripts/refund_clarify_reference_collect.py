"""Freeze counterbalanced turns and collect one CPU service at a time."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from llmguard.providers import ProviderError, SingleCall
from llmguard.runtime import inference
from llmguard.serde import parse
from scripts.qwen_base import BASE, sha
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
from scripts.refund_clarify_eval import number
from scripts.refund_clarify_reference import exchanges, validate_design
from scripts.refund_clarify_reference_train import OUT, TASKS, binding
from scripts.refund_clarify_reply_collect import FORMAT
from scripts.refund_eval import read
from scripts.refund_gguf import MODEL, limit_threads
from scripts.refund_q8 import vector

FOLDER = ROOT / "evidence/clarify-reference"
ENCODERS = ("base", "action", "slot")
PROMPT = """A customer gives an amount [sum]. An agent asks which of two alternatives it refers to.
Use the order of alternatives in the agent's question and the final answer. Return one digit.
"""
INSTRUCTIONS = {
    "general_action": PROMPT + "Return 1 for a requested refund and 0 for an original payment.",
    "general_slot": PROMPT + "Return 1 for the first alternative and 0 for the second alternative.",
}
READERS = (*ENCODERS, *INSTRUCTIONS)
SOURCES = (
    "reference",
    "reference_train",
    "reference_collect",
    "reference_eval",
    "reply_collect",
    "7b",
    "roles_eval",
)


def inventory():
    validate_design()
    parent = verified(DATA)
    rows = {c.key: digest(c.text) for part in ("train", "dev", "hold") for c in exchanges(part)}
    files = {f"scripts/refund_clarify_{s}.py" for s in SOURCES}
    files.update(
        (
            "scripts/refund_student.py",
            "scripts/refund_encoder.py",
            "scripts/refund_train.py",
            "scripts/refund_gguf.py",
        )
    )
    return dict(
        rows=rows,
        parent=digest(parent),
        files={p: sha(ROOT / p) for p in sorted(files)},
        runtime=parent["runtime"],
        tokenizer=parent["tokens"],
        threads=2,
        base=parent["models"]["base"],
        shards=PARTS,
        prompts=INSTRUCTIONS,
        schema=FORMAT,
        max_tokens=6,
        builds={t: binding(t) for t in TASKS},
    )


def verify_lock(lock):
    spec = inventory()
    check(digest(spec) == digest(lock["spec"]), "reference protocol changed")
    check(
        set(lock) == {"spec", "ids", "models"} and set(lock["models"]) == set(TASKS), "model list"
    )
    ids = lock["ids"]
    check(set(ids) == set(spec["rows"]), "token keys")
    for values in ids.values():
        check(
            1 <= len(values) <= 128
            and values[-1] == 151643
            and all(type(i) is int and 0 <= i < 151669 for i in values),
            "bad tokens",
        )
    hashes = {spec["base"]}
    for task in TASKS:
        obj = lock["models"][task]
        t, b = obj["training"], obj["build"]
        check(
            all(t[k] == v for k, v in spec["builds"][task].items())
            and t["adapter"] == b["adapter"]
            and t["revision"] == b["base"]
            and b["merged_projections"] == 8
            and [
                t[k]
                for k in (
                    "train",
                    "positive",
                    "seed",
                    "batch",
                    "first_layer",
                    "rank",
                    "lr",
                    "epochs",
                    "trainable",
                )
            ]
            == [192, 96, 411, 8, 24, 4, 0.001, 4, 81920]
            and len(t["loss"]) == 4
            and len(b["gguf"]) == 64,
            "adapter mismatch",
        )
        hashes.add(b["gguf"])
    check(len(hashes) == 3, "duplicated model")


def freeze(folder, models):
    from tokenizers import Tokenizer

    spec = inventory()
    check(sha(BASE / "tokenizer.json") == spec["tokenizer"], "wrong tokenizer")
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    check(tok.truncation is None and tok.padding is None, "wrong tokenizer settings")
    ids = {
        r.key: tok.encode(r.text).ids for part in ("train", "dev", "hold") for r in exchanges(part)
    }
    artifacts = {}
    for task in TASKS:
        loc = models / task
        build = read(loc / "cpu/build.json")
        check(
            build["gguf"] == sha(loc / "cpu" / MODEL)
            and build["adapter"] == sha(loc / "adapter.safetensors"),
            "weights",
        )
        artifacts[task] = dict(training=read(loc / "training.json"), build=build)
    doc = dict(spec=spec, ids=ids, models=artifacts)
    verify_lock(doc)
    save(folder / "lock.json.gz", doc)
    print("Reference study", digest(doc))


def batch(phase):
    if phase == "fit":
        return exchanges("train") + exchanges("dev")
    check(phase in ("first", "repeat"), "phase")
    rows = exchanges("hold")
    return rows if phase == "first" else rows[::-1]


def signature(lock, arm, phase, heads):
    check(
        (phase == "fit" and arm in ENCODERS and heads is None)
        or (
            phase in ("first", "repeat")
            and arm in READERS
            and heads
            and heads["lock"] == digest(lock)
        ),
        "phase or heads",
    )
    return digest([digest(lock), arm, phase, digest(heads)])


def validate(doc, lock, arm, phase, heads=None):
    identity = signature(lock, arm, phase, heads)
    check(
        doc["id"] == identity
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0
        and number(doc["ready_ms"]),
        "capture",
    )
    rows = batch(phase)
    check(list(doc["records"]) == [c.key for c in rows], "sequence mismatch")
    for c in rows:
        r = doc["records"][c.key]
        data = {k: r[k] for k in ("out", "usage", "ms")}
        check(
            number(r["ms"])
            and r == dict(**data, binding=digest([identity, c.key, digest(c.text), data])),
            "changed observation",
        )
        u = r["usage"]
        if arm in INSTRUCTIONS:
            check(r["out"] is None or (type(r["out"]) is int and r["out"] in (0, 1)), "class")
            check(
                (r["out"] is None and u is None)
                or (
                    type(u) is list
                    and len(u) == 2
                    and all(type(i) is int and 0 < i <= 2048 for i in u)
                    and u[1] <= 6
                ),
                "token count",
            )
        else:
            unpack(r["out"])
            check(digest(u) == digest([len(lock["ids"][c.key]), 0]), "token count")


def binary(service, text, arm):
    meter = SingleCall(service)
    try:
        result = parse(meter.generate(text, system=INSTRUCTIONS[arm], schema=FORMAT, max_tokens=6))
        check(type(result) is int and result in (0, 1), "not binary")
    except (ValueError, ProviderError):
        result = None
    return result, meter.usage


def collect(folder: Path, models: Path, arm: str, phase: str):
    import psutil
    from tokenizers import Tokenizer

    target = folder / f"{arm}-{phase}.json.gz"
    if target.exists():
        raise FileExistsError(target)
    limit_threads()
    lock = load(folder / "lock.json.gz")
    verify_lock(lock)
    heads = None if phase == "fit" else load(folder / "heads.json.gz")
    identity = signature(lock, arm, phase, heads)
    spec = lock["spec"]
    check(
        sha(SERVER) == spec["runtime"] and sha(BASE / "tokenizer.json") == spec["tokenizer"],
        "runtime changed",
    )
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    general = arm in INSTRUCTIONS
    if general:
        check(all(sha(WEIGHTS / k) == v for k, v in PARTS.items()), "model shards")
        path = WEIGHTS / next(iter(PARTS))
    else:
        path = PATHS["base"] if arm == "base" else models / arm / "cpu" / MODEL
        expected = spec["base"] if arm == "base" else lock["models"][arm]["build"]["gguf"]
        check(sha(path) == expected, "model binding")
    process = psutil.Process()
    before = set(process.children())
    records: dict[str, Any] = {}
    rows = batch(phase)
    for c in rows:
        check(
            spec["rows"][c.key] == digest(c.text) and lock["ids"][c.key] == tok.encode(c.text).ids,
            "different dialogue",
        )
    peak = 0
    now = time.perf_counter()
    with inference(SERVER, path, threads=2, pooling=None if general else "last") as service:
        ready = round(1000 * (time.perf_counter() - now), 3)
        if general:
            check(binary(service, "hello", arm)[0] is not None, "warmup")
        else:
            vector(service, [9707, 151643])
        (server,) = [
            p
            for p in process.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for i, c in enumerate(rows, 1):
            ids = lock["ids"][c.key]
            now = time.perf_counter()
            if general:
                out, usage = binary(service, c.text, arm)
            else:
                out, usage = pack(vector(service, ids)), [len(ids), 0]
            data = dict(out=out, usage=usage, ms=round(1000 * (time.perf_counter() - now), 4))
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[c.key] = dict(
                **data, binding=digest([identity, c.key, spec["rows"][c.key], data])
            )
            if i % 48 == 0:
                print(arm, phase, i, len(rows), flush=True)
    doc = dict(id=identity, ready_ms=ready, server_peak_bytes=peak, records=records)
    verify_lock(lock)
    validate(doc, lock, arm, phase, heads)
    save(target, doc)
    print(arm, phase, digest(doc), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "fit", "first", "repeat"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--models", type=Path, default=OUT)
    p.add_argument("--arm", choices=READERS)
    args = p.parse_args()
    if args.phase == "freeze":
        freeze(args.folder, args.models)
    elif args.arm:
        collect(args.folder, args.models, args.arm, args.phase)
    else:
        p.error("missing --arm")
