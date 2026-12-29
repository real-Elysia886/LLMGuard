"""Collect a short-reply transfer test without selecting new weights or thresholds."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from llmguard.runtime import inference
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify_chain_collect import FORMAT, SYSTEM, binary
from scripts.refund_clarify_collect import ROOT, SERVER, check, digest, load, pack, save, unpack
from scripts.refund_clarify_eval import number
from scripts.refund_gguf import limit_threads
from scripts.refund_q8 import vector
from scripts.refund_v7_collect import FOLDER, NEW, path_for, verify
from scripts.refund_v7_train import OUT
from scripts.refund_v8_data import cases

DEST = ROOT / "evidence/amount-v8"
READERS = ("compact", *NEW, "general7")
PHASES = ("first", "repeat")
FILES = (
    "docs/refund-v8-plan.md",
    "scripts/refund_v8_data.py",
    "scripts/refund_v8_collect.py",
    "scripts/refund_v8_eval.py",
    "scripts/refund_v7_collect.py",
    "scripts/refund_v7_data.py",
    "scripts/refund_clarify.py",
    "scripts/refund_clarify_collect.py",
    "scripts/refund_clarify_chain_collect.py",
    "scripts/refund_clarify_roles_eval.py",
    "scripts/refund_clarify_eval.py",
    "scripts/refund_q8.py",
    "llmguard/research_host.py",
    "llmguard/form_session.py",
    "llmguard/amount_reply.py",
    "llmguard/scope.py",
    "llmguard/session.py",
    "llmguard/ledger.py",
    "llmguard/runtime.py",
    "llmguard/utterance.py",
)


def inputs():
    previous = load(FOLDER / "lock.json.gz")
    verify(previous)
    heads = load(FOLDER / "heads.json.gz")
    check(heads["lock"] == digest(previous), "parent heads")
    data = cases()
    return dict(
        parent=digest(previous),
        heads=digest(heads),
        rows=data,
        order=list(data),
        prompt=SYSTEM,
        schema=FORMAT,
        budget=6,
        threads=2,
        readers=list(READERS),
        files={name: sha(ROOT / name) for name in FILES},
    )


def encode(rows):
    from tokenizers import Tokenizer

    path = BASE / "tokenizer.json"
    check(sha(path) == load(FOLDER / "lock.json.gz")["spec"]["tokenizer"], "tokenizer")
    tok = Tokenizer.from_file(str(path))
    check(tok.truncation is None and tok.padding is None, "tokenizer settings")
    return {k: tok.encode(r["visible"]).ids for k, r in rows.items()}


def validate_lock(lock):
    check(set(lock) == {"spec", "ids"} and digest(lock["spec"]) == digest(inputs()), "study drift")
    check(list(lock["ids"]) == lock["spec"]["order"] == list(lock["spec"]["rows"]), "input order")
    for ids in lock["ids"].values():
        check(
            1 <= len(ids) <= 128
            and all(type(i) is int and 0 <= i < 151669 for i in ids)
            and ids[-1] == 151643,
            "token range",
        )


def sequence(lock, arm, phase):
    check(arm in READERS and phase in PHASES, "reader")
    keys = lock["spec"]["order"]
    return (digest([digest(lock), arm, phase]), keys if phase == "first" else keys[::-1])


def validate(doc, lock, arm, phase):
    identity, order = sequence(lock, arm, phase)
    check(doc["id"] == identity and list(doc["records"]) == order, "capture order")
    check(
        number(doc["ready_ms"])
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0,
        "runtime",
    )
    check(doc["summary"] == digest({k: v for k, v in doc.items() if k != "summary"}), "summary")
    for k, row in doc["records"].items():
        t = lock["spec"]["rows"][k]["visible"]
        data = {field: row[field] for field in ("out", "ms", "usage")}
        check(
            number(data["ms"]) and row == dict(**data, binding=digest([identity, k, t, data])),
            "observation",
        )
        u, v = data["usage"], data["out"]
        if arm == "general7":
            check(v is None or type(v) is int and v in (0, 1), "choice")
            check(
                (u is None and v is None)
                or (
                    type(u) is list
                    and len(u) == 2
                    and all(type(i) is int and 0 < i <= 2048 for i in u)
                    and u[1] <= 6
                ),
                "usage",
            )
        else:
            unpack(v)
            check(digest(u) == digest([len(lock["ids"][k]), 0]), "encoding length")


def collect(folder: Path, lock, arm, phase):
    import psutil

    dest = folder / f"{arm}-{phase}.json.gz"
    if dest.exists():
        validate(load(dest), lock, arm, phase)
        return
    identity, keys = sequence(lock, arm, phase)
    spec = load(FOLDER / "lock.json.gz")["spec"]
    check(sha(SERVER) == spec["runtime"], "backend")
    weights = path_for(arm, OUT, spec)
    general = arm == "general7"
    client = psutil.Process()
    before = set(client.children())
    records = {}
    peak = 0
    start = time.perf_counter()
    with inference(SERVER, weights, threads=2, pooling=None if general else "last") as service:
        ready = round(1000 * (time.perf_counter() - start), 3)
        if general:
            check(binary(service, "hello", False)[0] is not None, "warmup")
        else:
            vector(service, [9707, 151643])
        (server,) = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for i, k in enumerate(keys, 1):
            text = lock["spec"]["rows"][k]["visible"]
            ids = lock["ids"][k]
            start = time.perf_counter()
            if general:
                out, usage = binary(service, text, False)
            else:
                out, usage = pack(vector(service, ids)), [len(ids), 0]
            r = dict(out=out, usage=usage, ms=round(1000 * (time.perf_counter() - start), 4))
            records[k] = dict(**r, binding=digest([identity, k, text, r]))
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            if i % 48 == 0:
                print(arm, phase, i, len(keys), flush=True)
    doc = dict(id=identity, records=records, ready_ms=ready, server_peak_bytes=peak)
    doc["summary"] = digest(doc)
    validate(doc, lock, arm, phase)
    check(
        all(sha(ROOT / k) == v for k, v in lock["spec"]["files"].items()), "changed during capture"
    )
    save(dest, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", *PHASES))
    parser.add_argument("--folder", type=Path, default=DEST)
    args = parser.parse_args()
    limit_threads()
    path = args.folder / "lock.json.gz"
    if args.phase == "freeze":
        spec = inputs()
        lock = dict(spec=spec, ids=encode(spec["rows"]))
        validate_lock(lock)
        save(path, lock)
        print("frozen", digest(lock))
    else:
        lock = load(path)
        validate_lock(lock)
        check(lock["ids"] == encode(lock["spec"]["rows"]), "encoding drift")
        for arm in READERS if args.phase == "first" else READERS[::-1]:
            collect(args.folder, lock, arm, args.phase)
