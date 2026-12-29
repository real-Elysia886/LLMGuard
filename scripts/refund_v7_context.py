"""Post-hoc matched last-turn control. No changes to the predeclared primary experiment."""

from __future__ import annotations

import argparse
import time

from llmguard.runtime import inference
from scripts.qwen_base import sha
from scripts.refund_clarify_chain_collect import FORMAT, SYSTEM, binary, opening
from scripts.refund_clarify_chain_eval import group, metrics
from scripts.refund_clarify_collect import ROOT, SERVER, check, digest, load, save
from scripts.refund_clarify_eval import latency, number
from scripts.refund_gguf import limit_threads
from scripts.refund_v7_collect import FOLDER, path_for, tasks, verify
from scripts.refund_v7_data import samples, scenes

OUT = ROOT / "evidence/amount-v7-context"
PHASES = ("first", "repeat")


def manifest():
    lock = load(FOLDER / "lock.json.gz")
    verify(lock)
    return dict(
        parent=digest(lock),
        heads=digest(load(FOLDER / "heads.json.gz")),
        plan=sha(ROOT / "docs/refund-v7-context-plan.md"),
        code=sha(ROOT / "scripts/refund_v7_context.py"),
        system=SYSTEM,
        format=FORMAT,
        budget=6,
        threads=2,
        inputs={p: list(tasks("compact", p).items()) for p in PHASES},
    )


def freeze():
    save(OUT / "lock.json.gz", manifest())


def protocol():
    lock = load(OUT / "lock.json.gz")
    check(digest(lock) == digest(manifest()), "matched protocol changed")
    return lock


def validate(doc, lock, phase):
    rows = tasks("compact", phase)
    identity = digest([digest(lock), phase])
    check(
        doc["id"] == identity and list(rows) == list(doc["records"]) and len(rows) == 120,
        "capture order",
    )
    check(
        doc["summary"] == digest({k: v for k, v in doc.items() if k != "summary"}),
        "capture summary",
    )
    check(
        number(doc["ready_ms"])
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0,
        "server",
    )
    for k, r in doc["records"].items():
        data = {f: r[f] for f in ("out", "usage", "ms")}
        check(
            number(r["ms"]) and r == dict(**data, binding=digest([identity, k, rows[k], data])),
            "binding",
        )
        value = r["out"]
        check(value is None or type(value) is int and value in (0, 1), "choice")
        u = r["usage"]
        check(
            (value is None and u is None)
            or (
                type(u) is list
                and len(u) == 2
                and all(type(n) is int and 0 < n <= 2048 for n in u)
                and u[1] <= 6
            ),
            "usage",
        )


def collect(phase):
    import psutil

    limit_threads()
    lock = protocol()
    dest = OUT / f"{phase}.json.gz"
    if dest.exists():
        validate(load(dest), lock, phase)
        return
    spec = load(FOLDER / "lock.json.gz")["spec"]
    check(sha(SERVER) == spec["runtime"], "runtime")
    path = path_for("general7", ROOT, spec)
    identity = digest([digest(lock), phase])
    client = psutil.Process()
    before = set(client.children())
    rows = tasks("compact", phase)
    records = {}
    peak = 0
    start = time.perf_counter()
    with inference(SERVER, path, threads=2, pooling=None) as svc:
        ready = round((time.perf_counter() - start) * 1000, 3)
        check(binary(svc, "hello", False)[0] is not None, "warmup")
        (server,) = [
            c
            for c in client.children()
            if c not in before and c.name().lower() == SERVER.name.lower()
        ]
        for i, (k, t) in enumerate(rows.items(), 1):
            start = time.perf_counter()
            out, usage = binary(svc, t, False)
            data = dict(out=out, usage=usage, ms=round((time.perf_counter() - start) * 1000, 4))
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[k] = dict(**data, binding=digest([identity, k, t, data]))
            if i % 30 == 0:
                print(phase, i, len(rows), flush=True)
    doc = dict(id=identity, records=records, ready_ms=ready, server_peak_bytes=peak)
    doc["summary"] = digest(doc)
    check(digest(protocol()) == digest(lock), "code changed during capture")
    validate(doc, lock, phase)
    save(dest, doc)


def evaluate():
    from scripts.refund_v7_eval import evaluate as original

    lock = protocol()
    parent = load(FOLDER / "report.json.gz")
    check(digest(original(FOLDER)) == digest(parent), "primary drift")
    result = {}
    for phase in PHASES:
        doc = load(OUT / f"{phase}.json.gz")
        validate(doc, lock, phase)
        previous = parent["arms"]["shared7"][phase]["raw"]
        picks = {k: v if opening(k) else doc["records"][k]["out"] for k, v in previous.items()}
        texts = samples("hold")
        groups = [group(c, picks, texts) for c in scenes("hold")]
        result[phase] = dict(
            source=digest(doc),
            raw=picks,
            groups=groups,
            overall=metrics(groups, picks),
            timing=latency(doc, 120),
            changed_input_decisions=sum(v != previous[k] for k, v in picks.items()),
        )
    a, b = result["first"], result["repeat"]
    return dict(
        parent=digest(parent),
        lock=digest(lock),
        **result,
        changed=sum(v != b["raw"][k] for k, v in a["raw"].items()),
        groups_changed=sum(x != y for x, y in zip(a["groups"], b["groups"], strict=True)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", *PHASES, "report", "verify"))
    action = p.parse_args().phase
    if action == "freeze":
        freeze()
    elif action in PHASES:
        collect(action)
    else:
        report = evaluate()
        path = OUT / "report.json.gz"
        if action == "report":
            save(path, report)
        else:
            check(digest(load(path)) == digest(report), "report drift")
        print(
            report["first"]["overall"], report["first"]["timing"], report["changed"], digest(report)
        )
