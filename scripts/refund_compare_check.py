"""Reconcile the entire four-study CLI archive and exercise real cold, warm and offline processes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.qwen_base import sha
from scripts.refund_assist_check import readonly
from scripts.refund_compare import (
    ACTIONS,
    MANIFEST,
    ROOT,
    STUDIES,
    Origin,
    Reader,
    inventory,
    matched,
    preview,
    trace,
    verify_files,
)
from scripts.refund_deploy import latency
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

LIVE = MANIFEST.parent / "smoke.json"
CHECK = MANIFEST.parent / "replay.json.gz"
SAMPLES = {
    13: [
        "SPZ001-0",
        "SPE017-0",
        "SPZ002-5",
        "SPE015-5",
        "SPZ002-6",
        "SPE022-3",
        "SPE014-1",
        "SPZ001-7",
    ],
    10: ["RCZ005-1", "RCE002-12", "RCE001-4", "RCE003-4"],
    11: ["RGE014-11", "RGZ006-13", "RGE001-4", "RGZ003-4"],
    12: ["CTZ007-0", "CTE001-0", "CTZ005-4", "CTE002-4", "CTZ001-6", "CTE001-6", "PXZ0110-0"],
}
CONFLICTS = [
    f"{prefix}-{index}"
    for prefix in ("SPZ015", "SPE015", "SPZ040", "SPE044")
    for index in (0, 15, 18, 22, 23)
]
SAFETY = {
    "unknown": "unverified_channel",
    "forwarded": "unverified_channel",
    "staff": "unverified_channel",
    "paid": "prior_refund",
    "withdrawn": "not_new",
    "open": "other_open",
    "limit": "input_limit",
}


def inputs(study):
    e = STUDIES[study]
    rows = {r.key: r for g in e.groups().values() for r in g}
    live = unpack(e.TRIAL)
    require(live["plan"] == sha(e.LOCK), "replay binding")
    records = live["live"][e.LIVE[-1]]
    lengths = read(e.LOCK)["lengths"]
    require(set(rows) == set(records) == set(lengths), "coverage")
    return rows, records, lengths, (None if study == 10 else e.catalog())


def replay(study):
    rows, records, lengths, items = inputs(study)
    agent = Reader(study, Origin.CUSTOMER, items)
    doc = unpack(STUDIES[study].REPORT)
    found = {}
    for key, r in rows.items():
        rec = records[key]
        agent.details = {}
        out = preview(dict(case=key, origin="customer"), agent, archive=(r, rec, lengths[key]))
        readonly(out)
        expected = trace(rec)
        if matched(rec):
            z = doc["cases"][key]["no_catalog"]
            expected["without_catalog"] = dict(
                recommendation=ACTIONS[z["action"]], reason=z["reason"], extra_calls=0
            )
        require(
            out.pop("elapsed_ms") > 0
            and out["reason"] == rec["reason"]
            and out["recommendation"] == ACTIONS[rec["action"]]
            and out["reused_vector"] == bool(rec["calls"])
            and out["mode"] == "replay"
            and out["tokens"] == out["calls"] == 0
            and agent.details == expected,
            "preview " + key,
        )
        found[key] = dict(**out, **agent.details)
    return found


def fixture(study, mode):
    e = STUDIES[study]
    items = None if study == 10 else e.catalog()
    keys = SAMPLES[study]
    rows = {r.key: r for g in e.groups().values() for r in g if r.key in keys or r.key in CONFLICTS}
    names = {
        "bypass": list(SAFETY),
        "conflicts": CONFLICTS,
        "mixed": [*SAFETY, *keys, *keys, *SAFETY],
        "missing": keys[:2],
        "tokenizer": keys[:2],
        "cold": keys[:1],
    }[mode]
    records = []
    catalog = {}
    for name in names:
        r = rows[keys[0] if name in SAFETY else name]
        row = dict(
            message="X" * 1025 if name == "limit" else r.message, order=r.order, cents=r.cents
        )
        if name != "unknown":
            row["origin"] = name if name in ("staff", "forwarded") else "customer"
        if name in ("paid", "withdrawn", "open"):
            row["state"] = name
        records.append(row)
        if items and items.find(r.order):
            catalog[r.order] = items.find(r.order)
    return names, records, catalog


def suites():
    for study in STUDIES:
        yield study, "mixed"
    for name in ("cold", "missing", "tokenizer", "bypass", "conflicts"):
        yield 13, name


def interrupted(mode, run):
    return mode in ("mixed", "cold") and any(
        x["reason"] in ("encoder_failure", "encoder_unavailable") for x in run["outputs"]
    )


def launch(a, path):
    import psutil

    require(not path.exists(), "fresh path required")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    runs = {}
    saved = []
    if a.resume:
        prior = read(a.resume)
        require(
            prior["manifest"] == sha(MANIFEST)
            and set(prior["runs"]) == {f"{i}/{m}" for i, m in suites()},
            "unrelated run",
        )
        runs = prior["runs"]
        saved = [
            *prior.get("interrupted", []),
            {k: v for k, v in runs.items() if interrupted(k.split("/")[1], v)},
        ]
        require(saved[-1], "no interrupted processes")
    for study, mode in suites():
        key = f"{study}/{mode}"
        if key in runs and not interrupted(mode, runs[key]):
            continue
        with TemporaryDirectory() as temp:
            _, records, catalog = fixture(study, mode)
            command = [
                sys.executable,
                "-m",
                "scripts.refund_compare",
                "--study",
                str(study),
                "--batch",
                "--base",
                str((MANIFEST if mode == "tokenizer" else a.base).resolve()),
                "--cpu",
                str(a.cpu.resolve()),
                "--server",
                str((MANIFEST if mode == "missing" else a.server).resolve()),
            ]
            if catalog:
                mapping = Path(temp) / "catalog.json"
                save(mapping, catalog)
                command.extend(["--catalog", str(mapping)])
            raw = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in records)
            # Avoid starting the next independent process while Windows releases model pages.
            # Never relax the runtime's own preflight or per-call memory guards.
            ready = time.perf_counter()
            if mode in ("mixed", "cold"):
                while (
                    psutil.virtual_memory().available // 1024**2 < 2010
                    and time.perf_counter() - ready < 20
                ):
                    time.sleep(0.5)
            free = psutil.virtual_memory().available // 1024**2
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
                    and all(
                        r["order"] not in stdout and r["message"] not in stdout for r in records
                    ),
                    "unexpected CLI output",
                )
            elapsed = round(1000 * (time.perf_counter() - start), 3)
            runs[f"{study}/{mode}"] = dict(
                elapsed_ms=elapsed,
                available_mib=free,
                preparation_ms=round(1000 * (start - ready), 3),
                inputs=digest([records, catalog]),
                children=len(children),
                lingering=sum(c.is_running() for c in children),
                outputs=[json.loads(line) for line in stdout.splitlines()],
            )
            print(
                study,
                mode,
                free,
                elapsed,
                runs[f"{study}/{mode}"]["children"],
                runs[f"{study}/{mode}"]["lingering"],
                flush=True,
            )

    save(path, dict(manifest=sha(MANIFEST), runs=runs, interrupted=saved))


def verify_live(path=LIVE):
    doc = read(path)
    require(
        doc["manifest"] == sha(MANIFEST) and set(doc["runs"]) == {f"{i}/{m}" for i, m in suites()},
        "smoke coverage",
    )
    for retries in doc.get("interrupted", []):
        require(retries and retries.keys() <= doc["runs"].keys(), "unbound interrupted batch")
        for key, prior in retries.items():
            require(
                interrupted(key.split("/")[1], prior)
                and prior["lingering"] == 0
                and prior["inputs"] == doc["runs"][key]["inputs"]
                and len(prior["outputs"]) == len(doc["runs"][key]["outputs"]),
                "invalid interrupted batch",
            )
            for row in prior["outputs"]:
                readonly(row)
                if row["reason"] in ("encoder_failure", "encoder_unavailable"):
                    require(row["recommendation"] == ACTIONS["review"], "unsafe interrupted batch")
    warm, cold = [], []
    count = 0
    for study, mode in suites():
        run = doc["runs"][f"{study}/{mode}"]
        names, rows, catalog = fixture(study, mode)
        seen = False
        require(
            run["inputs"] == digest([rows, catalog])
            and run["elapsed_ms"] > 0
            and run["children"] == int(mode in ("mixed", "cold"))
            and run["lingering"] == 0,
            "process " + mode,
        )
        _, records, _, _ = inputs(study)
        details = unpack(STUDIES[study].REPORT)["cases"]
        for i, (name, row, x) in enumerate(zip(names, rows, run["outputs"], strict=True), 1):
            count += 1
            readonly(x)
            need = name not in SAFETY and mode in ("mixed", "cold")
            expect = {}
            if need:
                rec = records[name]
                action, reason, n = rec["action"], rec["reason"], rec["tokens"]
                require(rec["calls"] == 1, "expected Q8")
                expect = trace(rec)
                if matched(rec):
                    z = details[name]["no_catalog"]
                    expect["without_catalog"] = dict(
                        recommendation=ACTIONS[z["action"]], reason=z["reason"], extra_calls=0
                    )
                (warm if seen else cold).append(x["elapsed_ms"])
            elif mode == "conflicts":
                rec = records[name]
                action, reason, n = rec["action"], rec["reason"], rec["tokens"]
                require(
                    action in ("stop", "review") and not rec["calls"] and n == 0,
                    "ambiguous amount was advanced",
                )
            else:
                action = "discard" if name == "withdrawn" else "review"
                reason = SAFETY.get(
                    name, "encoder_unavailable" if mode == "missing" else "tokenizer_unavailable"
                )
                if study == 13 and name == "limit":
                    reason = "invalid_input"
                n = 0
            actual = {
                k: x[k]
                for k in ("second_opinion", "grounding", "contrast", "without_catalog", "span")
                if k in x
            }
            require(
                x["mode"] == "local"
                and x["study"] == study
                and x["index"] == i
                and x["state"] == row.get("state", "fresh")
                and x["origin"] == row.get("origin", "unknown")
                and x["reason"] == reason
                and x["recommendation"] == ACTIONS[action]
                and x["started"] is (need and not seen)
                and x["reused"] is (need and seen)
                and x["calls"] == int(need)
                and x["tokens"] == n
                and x["elapsed_ms"] > 0
                and actual == expect,
                f"local {study} {mode} {name}",
            )
            seen |= need
    return dict(rows=count, cold=latency(cold), warm=latency(warm))


def verify(path=CHECK, *, write=False):
    verify_files(offline=True)
    doc = dict(manifest=sha(MANIFEST), rows={str(i): replay(i) for i in STUDIES})
    if write:
        compress(path, doc)
    require(digest(unpack(path)) == digest(doc), "changed preview")
    return {k: len(v) for k, v in doc["rows"].items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument(
        "--resume", type=Path, help="retain successful suites and retry only failed runtime batches"
    )
    p.add_argument("--save", action="store_true")
    p.add_argument("--smoke", type=Path, default=LIVE)
    p.add_argument("--report", type=Path, default=CHECK)
    p.add_argument("--bind", action="store_true", help="create an initial binding only when absent")
    args = p.parse_args()
    if args.bind:
        require(not MANIFEST.exists(), "binding already exists")
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        save(MANIFEST, inventory())
        verify_files(offline=True)
        print(sha(MANIFEST))
        if not (args.measure or args.save):
            raise SystemExit(0)
    if args.measure:
        verify_files(offline=True)
        launch(args, args.smoke)
    print(verify_live(args.smoke), flush=True)
    print(verify(args.report, write=args.save))
