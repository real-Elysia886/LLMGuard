"""Freeze role attribution inputs; collect explicit model trials with no test-time fitting."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llmguard.runtime import inference
from llmguard.scope import inspect_request
from llmguard.utterance import mask, normalize
from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_clarify_7b import PARTS, WEIGHTS, request
from scripts.refund_clarify_collect import (
    DATA,
    PATHS,
    ROOT,
    SERVER,
    check,
    digest,
    eligibility,
    load,
    pack,
    save,
    unpack,
    verified,
)
from scripts.refund_clarify_data import DOMAINS as PRIOR
from scripts.refund_clarify_demo import HEADS
from scripts.refund_clarify_roles import DOMAINS, split_rows
from scripts.refund_clarify_roles_train import PLAN, TARGET, inputs
from scripts.refund_clarify_stress import examples
from scripts.refund_clarify_transfer import BUSINESSES, original
from scripts.refund_data import training
from scripts.refund_eval import read
from scripts.refund_gguf import MODEL, limit_threads
from scripts.refund_q8 import vector
from scripts.utterance_features import corpus

FOLDER = ROOT / "evidence/clarify-roles"
Q8 = ("base", "task", "role")
READERS = (*Q8, "general7")
FILES = (
    "refund_clarify_roles",
    "refund_clarify_roles_train",
    "refund_clarify_roles_collect",
    "refund_clarify_roles_eval",
    "refund_clarify_7b",
    "refund_clarify_stress",
    "refund_clarify_demo",
)


def inventory() -> dict[str, Any]:
    parent = verified(DATA)
    heads = load(DATA / "heads.json.gz")
    check(digest(heads) == HEADS and heads["lock"] == digest(parent), "reference heads")
    existing = {mask(normalize(t)).casefold() for t in training(True)[0] + corpus()[0]}
    existing.update(c.visible().casefold() for c in [*original("hold"), *examples()])
    old_hashes = {r["visible"] for r in parent["records"].values()}
    known = set(BUSINESSES).union(*PRIOR.values())
    records = {}
    for part, n in (("train", 576), ("dev", 288), ("hold", 720)):
        check(
            not known.intersection(DOMAINS[part]) and len(set(DOMAINS[part])) == len(DOMAINS[part]),
            "business reuse",
        )
        known.update(DOMAINS[part])
        pool = split_rows(part)
        check(len(pool) == n, "size")
        for c in pool:
            text = c.visible()
            check(
                c.key not in records
                and text.casefold() not in existing
                and c.order not in text
                and str(c.cents // 100) not in text,
                "duplicate or unmasked " + c.key,
            )
            existing.add(text.casefold())
            if c.key.startswith("role-"):
                check(digest(text) not in old_hashes, "prior overlap")
            else:
                check(parent["records"][c.key]["raw"] == digest(asdict(c)), "wrong shared split")
            allowed = eligibility(c)
            field = inspect_request(c.text).question if allowed else None
            check(
                not allowed or field in ("amount", "details", "request", "intent"),
                "unknown question",
            )
            records[c.key] = dict(
                part=part, raw=digest(asdict(c)), masked=digest(text), field=field
            )
    return dict(
        parent=digest(parent),
        heads=HEADS,
        models={k: parent["models"][k] for k in ("base", "task")},
        parts=PARTS,
        plan=sha(PLAN),
        runtime=parent["runtime"],
        tokens=parent["tokens"],
        files={k: sha(ROOT / "scripts" / (k + ".py")) for k in FILES},
        records=records,
    )


def freeze(dest: Path, model: Path) -> None:
    from tokenizers import Tokenizer

    spec = inventory()
    check(sha(BASE / "tokenizer.json") == spec["tokens"], "tokenizer")
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    check(tokenizer.padding is None and tokenizer.truncation is None, "tokenizer config")
    spec["training"] = read(model / "training.json")
    spec["export"] = read(model / "cpu/build.json")
    check(sha(model / "cpu" / MODEL) == spec["export"]["gguf"], "model")
    spec["models"]["role"] = spec["export"]["gguf"]
    spec["models"]["general7"] = digest(PARTS)
    for part in DOMAINS:
        for c in split_rows(part):
            ids = tokenizer.encode(c.visible()).ids
            check(1 <= len(ids) <= 128 and ids[-1] == 151643, "pooling")
            spec["records"][c.key]["ids"] = ids
    validate_lock(spec)
    save(dest / "lock.json.gz", spec)
    print(digest(spec), len(spec["records"]), flush=True)


def validate_lock(spec: dict[str, Any]) -> None:
    clean = inventory()
    for k, row in clean["records"].items():
        ids = spec["records"][k]["ids"]
        check(
            1 <= len(ids) <= 128
            and ids[-1] == 151643
            and all(type(i) is int and 0 <= i < 151669 for i in ids),
            "invalid pooling",
        )
        row["ids"] = ids
    train = spec["training"]
    build = spec["export"]
    check(
        train["data"] == digest(inputs())
        and train["revision"] == build["base"] == REVISION
        and train["source"] == clean["files"]["refund_clarify_roles_train"]
        and train["adapter"] == build["adapter"]
        and train["plan"] == clean["plan"]
        and train["train"] == 576
        and train["positive"] == 240
        and train["trainable"] == 81920
        and train["epochs"] == len(train["loss"]) == 4
        and train["rank"] == 4
        and train["seed"] == 411
        and train["first_layer"] == 24
        and train["lr"] == 0.001
        and train["batch"] == 8
        and build["merged_projections"] == 8,
        "training",
    )
    clean.update(training=train, export=build)
    clean["models"].update(role=build["gguf"], general7=digest(PARTS))
    check(
        len(set(clean["models"].values())) == 4 and digest(clean) == digest(spec), "changed inputs"
    )


def sequence(spec: dict[str, Any], stage: str):
    if stage == "fit":
        return split_rows("train") + split_rows("dev")
    check(stage == "hold", "invalid phase")
    return [c for c in split_rows("hold") if spec["records"][c.key]["field"]]


def signature(spec: dict[str, Any], phase: str, arm: str, heads: Any) -> str:
    check(arm in READERS and not (phase == "fit" and arm == "general7"), "invalid arm")
    check(
        (phase == "fit" and heads is None)
        or (phase == "hold" and heads and heads["lock"] == digest(spec)),
        "heads",
    )
    return digest([digest(spec), phase, arm, digest(heads)])


def validate_trial(
    doc: dict[str, Any], spec: dict[str, Any], phase: str, arm: str, heads=None
) -> None:
    from scripts.refund_clarify_eval import number

    identity = signature(spec, phase, arm, heads)
    check(
        doc["id"] == identity
        and number(doc["ready_ms"])
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0,
        "wrong trial",
    )
    check(list(doc["records"]) == [c.key for c in sequence(spec, phase)], "wrong order")
    for k, r in doc["records"].items():
        data = {a: r[a] for a in ("out", "usage", "ms")}
        check(
            r == dict(**data, binding=digest([identity, k, data])) and number(r["ms"]),
            "invalid row",
        )
        if arm == "general7":
            choice = r["out"]
            usage = r["usage"]
            check(choice is None or (type(choice) is int and 0 <= choice <= 4), "invalid choice")
            check(
                (choice is None and usage is None)
                or (
                    type(usage) is list
                    and len(usage) == 2
                    and all(type(i) is int and 0 < i <= 2048 for i in usage)
                    and usage[1] <= 6
                ),
                "generation budget",
            )
        else:
            unpack(r["out"])
            check(r["usage"] == [len(spec["records"][k]["ids"]), 0], "token budget")


def collect(folder: Path, model: Path, spec: dict[str, Any], phase: str, arm: str) -> None:
    import psutil
    from tokenizers import Tokenizer

    limit_threads()
    target = folder / f"{arm}-{phase}.json.gz"
    if target.exists():
        raise FileExistsError(target)
    heads = None if phase == "fit" else load(folder / "heads.json.gz")
    identity = signature(spec, phase, arm, heads)
    check(
        sha(SERVER) == spec["runtime"] and sha(BASE / "tokenizer.json") == spec["tokens"], "runtime"
    )
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    general = arm == "general7"
    if general:
        for filename, expected in PARTS.items():
            check(sha(WEIGHTS / filename) == expected, "shard")
        path = WEIGHTS / next(iter(PARTS))
    else:
        path = model / "cpu" / MODEL if arm == "role" else PATHS[arm]
        check(sha(path) == spec["models"][arm], "wrong Q8")
    batch = sequence(spec, phase)
    client = psutil.Process()
    before = set(client.children())
    peak = 0
    records = {}
    start = time.perf_counter()
    with inference(SERVER, path, threads=2, pooling=None if general else "last") as service:
        ready = round(1000 * (time.perf_counter() - start), 3)
        if general:
            check(request(service, "hello")["out"] is not None, "warmup error")
        else:
            vector(service, [9707, 151643])
        (server,) = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for index, c in enumerate(batch, 1):
            text = c.visible()
            ids = spec["records"][c.key]["ids"]
            check(tokenizer.encode(text).ids == ids, "changed tokenizer")
            if general:
                row = request(service, text)
            else:
                begin = time.perf_counter()
                value = pack(vector(service, ids))
                row = dict(
                    out=value,
                    usage=[len(ids), 0],
                    ms=round((time.perf_counter() - begin) * 1000, 4),
                )
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[c.key] = dict(**row, binding=digest([identity, c.key, row]))
            if index % 120 == 0:
                print(phase, arm, index, len(batch), flush=True)
    doc = dict(id=identity, ready_ms=ready, server_peak_bytes=peak, records=records)
    validate_lock(spec)
    validate_trial(doc, spec, phase, arm, heads)
    save(target, doc)
    print(phase, arm, digest(doc), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "fit", "hold"))
    p.add_argument("--arm", choices=READERS)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--model", type=Path, default=TARGET)
    args = p.parse_args()
    if args.phase == "freeze":
        freeze(args.folder, args.model)
    elif args.arm:
        locked = load(args.folder / "lock.json.gz")
        validate_lock(locked)
        collect(args.folder, args.model, locked, args.phase, args.arm)
    else:
        p.error("--arm required")
