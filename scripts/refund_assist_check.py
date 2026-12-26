"""Check all read-only results, amount collisions, warm reuse and local process cleanup."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from llmguard.utterance import candidate
from scripts.qwen_base import sha
from scripts.refund_assist import ACTIONS, MANIFEST, ROOT, inconsistent, preview, verify_runtime
from scripts.refund_deploy import latency
from scripts.refund_eval import read
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver_check import observe
from scripts.refund_resolver_host import source
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_transfer_check import runtime
from scripts.refund_transfer_data import save

LIVE = DATA / "refund-assist-smoke.json"
CHECK = DATA / "refund-assist-report.json"
HALVES = DATA / "refund-assist-amount.json"
BASE = "RVZ005-0"
REPEAT = ("RVZ005-0", "RVE011-3", "RVE025-9", "RVZ002-9")
SPECIAL = {
    "unknown": "unverified_channel",
    "staff": "unverified_channel",
    "forwarded": "unverified_channel",
    "withdrawn": "not_new",
    "open": "other_open",
    "paid": "prior_refund",
    "low": "balance",
    "amount": "amount",
    "scope": "scope",
    "limit": "input_limit",
    "fraction": "amount_interpretation",
    "stop": "withdrawal_guard",
    "other": "possible_payee",
}
STOPS = {
    "withdrawn": "discard",
    "low": "discard",
    "amount": "discard",
    "scope": "discard",
    "stop": "stop",
}


def perturb(rows):
    for r in rows.values():
        if inconsistent(r.message):
            p = candidate(r.message).proposal
            require(
                p and p.order_id == r.order and 2 * p.amount_cents == r.cents, "collision fixture"
            )
            yield replace(r, cents=p.amount_cents)


def collision(opts, path):
    agent, cases, _, lengths = source()
    require(not path.exists(), "choose a fresh path")
    records = {}
    with encoder_for(opts.cpu, opts.base, opts.server) as (enc, _):
        for r in perturb(cases):
            records[r.key] = measured(enc, agent, r, lengths[r.key], io.StringIO(), {})
    save(path, dict(manifest=sha(MANIFEST), stats=enc.stats, records=records))


def readonly(v):
    require(
        v["read_only"] is True and v["questions_sent"] == v["receipts_created"] == 0,
        "unexpected side effect",
    )


def rebuild(half):
    verify_runtime(offline=True)
    agent, cases, records, lengths = source()
    changed = {}

    def replay(r, rec):
        out = preview(dict(case=r.key, origin="customer"), agent, archive=(r, rec, lengths[r.key]))
        readonly(out)
        require(
            out["mode"] == "replay"
            and out["tokens"] == out["calls"] == 0
            and out.pop("elapsed_ms") > 0,
            "replay cost",
        )
        if inconsistent(r.message):
            require(
                not out["reused_vector"]
                and out["recommendation"] == ACTIONS["review"]
                and out["reason"] == "amount_interpretation",
                "scaled amount",
            )
        else:
            require(
                out["recommendation"] == ACTIONS[rec["action"]]
                and out["reason"] == rec["reason"]
                and out["reused_vector"] == bool(rec["calls"]),
                "unexpected recommendation",
            )
        return out

    actual = {k: replay(r, records[k]) for k, r in cases.items()}
    doc = read(half)
    runtime(doc["stats"])
    require(doc["manifest"] == sha(MANIFEST), "wrong binding")
    for r in perturb(cases):
        rec = doc["records"][r.key]
        observe(agent, r, lengths[r.key], rec, rec)
        changed[r.key] = dict(cents=r.cents, **replay(r, rec))
    require(len(changed) == 5 and set(changed) == set(doc["records"]), "counterfactual coverage")
    return dict(archive=sha(MANIFEST), collision=sha(half), replay=actual, halves=changed)


def sample(name, rows):
    key = {"fraction": "RVE012-1", "stop": "RVE001-6", "other": "RVE025-10"}.get(
        name, name if name in REPEAT else BASE
    )
    r = rows[key]
    return dict(
        message="x" * 1025 if name == "limit" else r.message,
        order="XX883" if name == "scope" else r.order,
        paid=1 if name == "low" else 10000,
        cents=r.cents // 2 if name == "fraction" else r.cents + int(name == "amount"),
        state=name if name in ("withdrawn", "paid", "open") else "fresh",
        **(
            {}
            if name == "unknown"
            else dict(origin=name if name in ("staff", "forwarded") else "customer")
        ),
    )


def series():
    return dict(
        batch=list(SPECIAL) + list(REPEAT) * 4 + list(SPECIAL),
        cold=[BASE],
        missing=[BASE, BASE, "stop"],
        tokenizer=[BASE, BASE, "other"],
        bypass=list(SPECIAL),
    )


def launch(a, path):
    import psutil

    require(not path.exists(), "choose a fresh path")
    rows = source()[1]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    runs = {}
    for mode, names in series().items():
        command = [
            sys.executable,
            "-m",
            "scripts.refund_assist",
            "--batch",
            "--base",
            str((MANIFEST if mode == "tokenizer" else a.base).resolve()),
            "--cpu",
            str(a.cpu.resolve()),
            "--server",
            str((MANIFEST if mode == "missing" else a.server).resolve()),
        ]
        records = [sample(k, rows) for k in names]
        raw = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in records)
        start = time.perf_counter()
        children = set()
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf8",
        ) as task:
            proc = psutil.Process(task.pid)
            first = raw
            while True:
                try:
                    stdout, stderr = task.communicate(input=first, timeout=0.08)
                    break
                except subprocess.TimeoutExpired:
                    first = None
                    if time.perf_counter() - start > 120:
                        # Stop only the encoder children owned by this CLI.
                        for child in children:
                            try:
                                child.terminate()
                            except psutil.NoSuchProcess:
                                pass
                        try:
                            task.communicate(timeout=12)
                        except subprocess.TimeoutExpired:
                            task.kill()
                        raise TimeoutError(mode) from None
                    try:
                        children.update(
                            c
                            for c in proc.children(recursive=True)
                            if c.name().casefold() == a.server.name.casefold()
                        )
                    except psutil.NoSuchProcess:
                        pass
            require(
                task.returncode == 0
                and not stderr
                and all(r["order"] not in stdout and r["message"] not in stdout for r in records),
                "unexpected CLI output",
            )
        elapsed = round(1000 * (time.perf_counter() - start), 3)
        runs[mode] = dict(
            elapsed_ms=elapsed,
            inputs=digest(records),
            children=len(children),
            lingering=sum(c.is_running() for c in children),
            outputs=[json.loads(line) for line in stdout.splitlines()],
        )
        print(mode, elapsed, runs[mode]["children"], runs[mode]["lingering"], flush=True)
    save(path, dict(manifest=sha(MANIFEST), runs=runs))


def verify_live(path=LIVE):
    data = read(path)
    _, rows, records, _ = source()
    require(data["manifest"] == sha(MANIFEST) and set(data["runs"]) == set(series()), "CLI binding")
    warm = []
    cold = []
    for mode, names in series().items():
        run = data["runs"][mode]
        require(
            run["inputs"] == digest([sample(k, rows) for k in names])
            and run["elapsed_ms"] > 0
            and run["children"] == int(mode in ("batch", "cold"))
            and run["lingering"] == 0,
            "runtime lifecycle " + mode,
        )
        seen = False
        for i, (name, row) in enumerate(zip(names, run["outputs"], strict=True), 1):
            readonly(row)
            rec = records[name] if name in REPEAT else None
            req = sample(name, rows)
            if name in SPECIAL:
                expect, reason = STOPS.get(name, "review"), SPECIAL[name]
            elif mode in ("missing", "tokenizer"):
                expect, reason = (
                    "review",
                    "encoder_unavailable" if mode == "missing" else "tokenizer_unavailable",
                )
            else:
                expect, reason = rec["action"], rec["reason"]
            need = bool(rec and mode in ("batch", "cold"))
            require(
                row["index"] == i
                and row["mode"] == "local"
                and row["state"] == req["state"]
                and row["origin"] == req.get("origin", "unknown")
                and row["recommendation"] == ACTIONS[expect]
                and row["reason"] == reason
                and row["calls"] == int(need)
                and row["tokens"] == (rec["tokens"] if need else 0)
                and row["started"] is (need and not seen)
                and row["reused"] is (need and seen)
                and row["elapsed_ms"] > 0,
                "case " + mode + "/" + name,
            )
            if need:
                require(
                    row.get("role") == rec.get("role", {}).get("scores", {}).get("both"),
                    "different role",
                )
                (warm if seen else cold).append(row["elapsed_ms"])
                seen = True
    return dict(rows=sum(map(len, series().values())), cold=latency(cold), warm=latency(warm))


def verify(path=CHECK, half=HALVES, *, write=False):
    report = rebuild(half)
    if write:
        save(path, report)
    require(digest(report) == digest(read(path)), "changed read-only report")
    return {k: r["archived"]["action"] for k, r in report["halves"].items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--smoke", type=Path, default=LIVE)
    p.add_argument("--report", type=Path, default=CHECK)
    p.add_argument("--half", type=Path, default=HALVES)
    opt = p.parse_args()
    if opt.measure:
        verify_runtime(offline=True)
        collision(opt, opt.half)
        launch(opt, opt.smoke)
    print(verify_live(opt.smoke))
    print(verify(opt.report, opt.half, write=opt.save))
