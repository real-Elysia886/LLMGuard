"""Freeze the compact reply experiment and collect bound, reproducible CPU observations."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

from llmguard.runtime import inference
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify_7b import PARTS as SHARDS
from scripts.refund_clarify_7b import WEIGHTS
from scripts.refund_clarify_chain_collect import FOLDER as PARENT
from scripts.refund_clarify_chain_collect import binary, models, opening, verify_lock
from scripts.refund_clarify_collect import (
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
from scripts.refund_clarify_reply_train import OUT as OLD
from scripts.refund_eval import read
from scripts.refund_gguf import MODEL, limit_threads
from scripts.refund_q8 import vector
from scripts.refund_v7_data import PARTS, SEEDS, compact, samples, validate
from scripts.refund_v7_train import OUT, binding

FOLDER = ROOT / "evidence/amount-v7"
NEW = tuple(f"s{s}" for s in SEEDS)
FIT = ("compact", "full", *NEW)
HOLD = ("task", "base", "compact", "reply", *NEW, "general7")
PHASES = ("fit", "first", "repeat")
FILES = (
    "docs/refund-v7-plan.md",
    "scripts/refund_v7_data.py",
    "scripts/refund_v7_train.py",
    "scripts/refund_v7_collect.py",
    "scripts/refund_v7_eval.py",
    "scripts/refund_clarify_roles_eval.py",
    "scripts/refund_clarify_chain_eval.py",
    "scripts/refund_clarify_chain_collect.py",
)


def tasks(arm, phase):
    check(phase in PHASES and arm in (FIT if phase == "fit" else HOLD), "unexpected run")
    rows = {}
    for part in ("train", "dev", "cal") if phase == "fit" else ("hold",):
        for k, t in samples(part).items():
            if arm not in ("base", "general7") and opening(k) != (arm == "task"):
                continue
            rows[k] = compact(t) if arm in ("compact", *NEW) else t
    return dict(reversed(list(rows.items()))) if phase == "repeat" else rows


def inventory(training):
    parent = load(PARENT / "lock.json.gz")
    verify_lock(parent)
    s = parent["spec"]
    check([digest(m) for m in models()] == s["heads"], "frozen heads")
    check(set(training) == set(NEW), "replicas")
    for name, seed in zip(NEW, SEEDS, strict=True):
        record = training[name]["training"]
        build = training[name]["build"]
        check(
            all(record[k] == v for k, v in binding(seed).items())
            and record["adapter"] == build["adapter"]
            and record["revision"] == build["base"]
            and record["train"] == 216
            and record["positive"] == 108
            and record["rank"] == 4
            and record["trainable"] == 81920
            and record["epochs"] == len(record["loss"]) == 4
            and record["batch"] == 8
            and record["first_layer"] == 24
            and record["lr"] == 0.001
            and build["merged_projections"] == 8,
            "training protocol",
        )
    check(len({t["build"]["gguf"] for t in training.values()}) == len(SEEDS), "identical weights")
    return dict(
        schema="reply.v7",
        parent=digest(parent),
        threads=2,
        partitions=validate(),
        files={f: sha(ROOT / f) for f in FILES},
        training=training,
        tokenizer=s["tokenizer"],
        runtime=s["runtime"],
        shards=SHARDS,
        weights={**s["weights"], **{arm: t["build"]["gguf"] for arm, t in training.items()}},
    )


def prompts():
    rows = {k: v for p in PARTS for k, v in samples(p).items()}
    return {**rows, **{k + ".short": compact(t) for k, t in rows.items() if not opening(k)}}


def tokens(lock):
    from tokenizers import Tokenizer

    path = BASE / "tokenizer.json"
    check(sha(path) == lock["spec"]["tokenizer"], "tokenizer")
    tok = Tokenizer.from_file(str(path))
    check(tok.truncation is None and tok.padding is None, "tokenizer settings")
    return {k: tok.encode(v).ids for k, v in prompts().items()}


def verify(lock):
    check(
        set(lock) == {"spec", "ids"}
        and digest(lock["spec"]) == digest(inventory(lock["spec"]["training"])),
        "experiment drift",
    )
    rows = prompts()
    check(list(lock["ids"]) == list(rows), "missing prompt")
    for ids in lock["ids"].values():
        check(
            1 <= len(ids) <= 128
            and ids[-1] == 151643
            and all(type(v) is int and 0 <= v < 151669 for v in ids),
            "token range",
        )


def freeze(folder, model_dir):
    training = {}
    for name in NEW:
        d = model_dir / name[1:]
        training[name] = dict(training=read(d / "training.json"), build=read(d / "cpu/build.json"))
    lock = dict(spec=inventory(training))
    lock["ids"] = tokens(lock)
    verify(lock)
    save(folder / "lock.json.gz", lock)
    print("frozen", digest(lock), len(lock["ids"]), flush=True)


def validate_capture(doc, lock, arm, phase, heads):
    identity = digest([digest(lock), arm, phase, digest(heads)])
    check(
        (heads is None) == (phase == "fit")
        and doc["id"] == identity
        and number(doc["ready_ms"])
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0,
        "capture",
    )
    check(
        doc["summary"] == digest({k: v for k, v in doc.items() if k != "summary"}),
        "capture metadata",
    )
    rows = tasks(arm, phase)
    check(list(doc["records"]) == list(rows), "row order")
    for k, r in doc["records"].items():
        data = {f: r[f] for f in ("out", "usage", "ms")}
        check(
            number(r["ms"]) and r == dict(**data, binding=digest([identity, k, rows[k], data])),
            "observation",
        )
        out, u = r["out"], r["usage"]
        if arm == "general7":
            check(out is None or type(out) is int and out in (0, 1), "binary output")
            check(
                (out is None and u is None)
                or (
                    type(u) is list
                    and len(u) == 2
                    and all(type(v) is int and 0 < v <= 2048 for v in u)
                    and u[1] <= 6
                ),
                "usage",
            )
        else:
            unpack(out)
            ids = lock["ids"][k + (".short" if arm in ("compact", *NEW) else "")]
            check(digest(u) == digest([len(ids), 0]), "usage")


def path_for(arm, model_dir, spec):
    if arm == "general7":
        check(all(sha(WEIGHTS / k) == v for k, v in SHARDS.items()), "7B shards")
        return WEIGHTS / next(iter(SHARDS))
    name = "base" if arm in ("compact", "full") else arm
    if name in NEW:
        path = model_dir / name[1:] / "cpu" / MODEL
    elif name == "reply":
        path = OLD / "cpu" / MODEL
    else:
        path = PATHS[name]
    check(sha(path) == spec["weights"][name], "changed weights")
    return path


def collect(folder, model_dir, arm, phase, lock, heads):
    import psutil

    rows = tasks(arm, phase)
    key = digest([digest(lock), arm, phase, digest(heads)])
    dest = folder / f"{arm}-{phase}.json.gz"
    if dest.exists():
        validate_capture(load(dest), lock, arm, phase, heads)
        print("previously captured", dest, flush=True)
        return
    path = path_for(arm, model_dir, lock["spec"])
    general = arm == "general7"
    client = psutil.Process()
    before = set(client.children())
    peak = 0
    records = {}
    start = time.perf_counter()
    with inference(SERVER, path, threads=2, pooling=None if general else "last") as svc:
        ready = round(1000 * (time.perf_counter() - start), 3)
        if general:
            check(binary(svc, "hello", True)[0] is not None, "warmup")
        else:
            vector(svc, [9707, 151643])
        (server,) = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for i, (k, t) in enumerate(rows.items(), 1):
            ids = lock["ids"][k + (".short" if arm in ("compact", *NEW) else "")]
            start = time.perf_counter()
            if general:
                out, usage = binary(svc, t, opening(k))
            else:
                out, usage = pack(vector(svc, ids)), [len(ids), 0]
            r = dict(out=out, usage=usage, ms=round(1000 * (time.perf_counter() - start), 4))
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[k] = dict(**r, binding=digest([key, k, t, r]))
            if i % 60 == 0:
                print(arm, phase, i, len(rows), flush=True)
    doc = dict(
        id=key,
        ready_ms=ready,
        server_peak_bytes=peak,
        records=records,
        system=[
            platform.python_version(),
            platform.system(),
            platform.machine(),
            platform.processor(),
        ],
    )
    doc["summary"] = digest(doc)
    check(
        all(sha(ROOT / f) == v for f, v in lock["spec"]["files"].items()),
        "code changed during capture",
    )
    validate_capture(doc, lock, arm, phase, heads)
    save(dest, doc)
    print(arm, phase, len(rows), digest(doc), flush=True)


def run(folder, model_dir, phase):
    limit_threads()
    lock = load(folder / "lock.json.gz")
    verify(lock)
    check(lock["ids"] == tokens(lock) and sha(SERVER) == lock["spec"]["runtime"], "backend drift")
    heads = None
    if phase != "fit":
        from scripts.refund_v7_eval import fit

        heads = load(folder / "heads.json.gz")
        check(digest(fit(folder, lock)) == digest(heads), "refit drift")
    for arm in FIT if phase == "fit" else HOLD if phase == "first" else HOLD[::-1]:
        collect(folder, model_dir, arm, phase, lock, heads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", *PHASES))
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--models", type=Path, default=OUT)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.folder, args.models)
    else:
        run(args.folder, args.models, args.phase)
