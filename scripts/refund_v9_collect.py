"""Freeze the matched hard-negative experiment and collect bound, reproducible CPU observations."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

from llmguard.runtime import inference
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify_7b import PARTS as SHARDS
from scripts.refund_clarify_7b import WEIGHTS
from scripts.refund_clarify_chain_collect import (
    ASK,
    FORMAT,
    SYSTEM,
    binary,
    models,
    opening,
    verify_lock,
)
from scripts.refund_clarify_chain_collect import FOLDER as PARENT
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
from scripts.refund_eval import read
from scripts.refund_gguf import MODEL, limit_threads
from scripts.refund_q8 import vector
from scripts.refund_v7_collect import FOLDER as PRIOR
from scripts.refund_v7_collect import verify as prior_verify
from scripts.refund_v9_data import prompts, validate
from scripts.refund_v9_samples import SEEDS, samples
from scripts.refund_v9_train import OUT, binding

FOLDER = ROOT / "evidence/amount-v9"
NEW = tuple(f"s{s}" for s in SEEDS)
FIT = ("base", *NEW)
HOLD = ("task", "base", "old411", *NEW, "general7")
PHASES = ("fit", "first", "repeat")
FILES = (
    "docs/refund-v9-plan.md",
    "scripts/refund_v9_data.py",
    "scripts/refund_v9_samples.py",
    "scripts/refund_v9_train.py",
    "scripts/refund_v9_collect.py",
    "scripts/refund_v9_eval.py",
    "scripts/refund_v9_dialogue.py",
    "scripts/refund_v8_data.py",
    "scripts/refund_v7_collect.py",
    "scripts/refund_v7_data.py",
    "scripts/refund_clarify_roles_eval.py",
    "scripts/refund_clarify_reply_eval.py",
    "scripts/refund_clarify_chain_collect.py",
    "scripts/refund_clarify.py",
    "scripts/refund_clarify_collect.py",
    "scripts/refund_student.py",
    "scripts/refund_q8.py",
    "scripts/refund_gguf.py",
    "llmguard/form_session.py",
    "llmguard/amount_reply.py",
    "llmguard/study_host.py",
    "llmguard/research_host.py",
    "llmguard/session.py",
    "llmguard/source_guard.py",
    "llmguard/live.py",
    "llmguard/scope.py",
    "llmguard/ledger.py",
    "llmguard/runtime.py",
    "llmguard/utterance.py",
)


def calibration_rows():
    return {k: t for p in ("train", "dev", "cal") for k, t in samples(p).items()}


def tasks(arm, phase):
    check(phase in PHASES and arm in (FIT if phase == "fit" else HOLD), "unexpected run")
    if phase == "fit":
        return calibration_rows()
    rows = {
        k: t
        for k, t in prompts().items()
        if arm in ("base", "general7") or opening(k) == (arm == "task")
    }
    return dict(reversed(list(rows.items()))) if phase == "repeat" else rows


def inventory(training):
    v7 = load(PRIOR / "lock.json.gz")
    prior_verify(v7)
    old_heads = load(PRIOR / "heads.json.gz")
    check(old_heads["lock"] == digest(v7), "prior calibration")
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
        schema="reply.v9",
        old_heads=digest(old_heads),
        old_lock=digest(v7),
        prompts=[ASK, SYSTEM],
        format=FORMAT,
        budget=6,
        parent=digest(parent),
        threads=2,
        partitions=validate(),
        files={f: sha(ROOT / f) for f in FILES},
        training=training,
        tokenizer=s["tokenizer"],
        runtime=s["runtime"],
        shards=SHARDS,
        weights={
            **s["weights"],
            "old411": v7["spec"]["weights"]["s411"],
            **{arm: t["build"]["gguf"] for arm, t in training.items()},
        },
    )


def tokens(lock):
    from tokenizers import Tokenizer

    path = BASE / "tokenizer.json"
    check(sha(path) == lock["spec"]["tokenizer"], "tokenizer")
    tok = Tokenizer.from_file(str(path))
    check(tok.truncation is None and tok.padding is None, "tokenizer settings")
    return {k: tok.encode(v).ids for k, v in {**calibration_rows(), **prompts()}.items()}


def verify(lock):
    check(
        set(lock) == {"spec", "ids", "encoding"}
        and digest(lock["spec"]) == digest(inventory(lock["spec"]["training"])),
        "experiment drift",
    )
    rows = {**calibration_rows(), **prompts()}
    check(lock["encoding"] == digest(lock["ids"]), "encoding")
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
    lock["encoding"] = digest(lock["ids"])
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
    check(type(doc.get("system")) is list and len(doc["system"]) == 4, "system")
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
            ids = lock["ids"][k]
            check(digest(u) == digest([len(ids), 0]), "usage")


def path_for(arm, model_dir, spec):
    if arm == "general7":
        check(all(sha(WEIGHTS / k) == v for k, v in SHARDS.items()), "7B shards")
        return WEIGHTS / next(iter(SHARDS))
    name = arm
    if name in NEW:
        path = model_dir / name[1:] / "cpu" / MODEL
    elif name == "old411":
        from scripts.refund_v7_train import OUT as V7

        path = V7 / "411" / "cpu" / MODEL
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
            ids = lock["ids"][k]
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
        from scripts.refund_v9_eval import fit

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
