"""Exercise the real CLI using invented messages, plus replay the entire eighth trial."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_advisor import (
    ACTIONS,
    MANIFEST,
    ROOT,
    Origin,
    SpeakerAgent,
    advise,
    check_files,
    stopped,
)
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_eval import read
from scripts.refund_history_check import setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require
from scripts.refund_speaker_eval import LOCK, TRIAL, groups
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

REPORT = DATA / "refund-advisor-report.json"
LIVE = DATA / "refund-advisor-smoke.json"
SAMPLES = {
    "owner": ("ACZ002-0", "current_context"),
    "representative": ("ACZ002-1", "speaker_uncertain"),
    "english": ("ACE003-6", "agreement"),
    "withdrawal": ("ACE020-4", "withdrawal_guard"),
    "unknown": ("ACZ002-0", "unverified_channel"),
    "open": ("ACZ002-0", "other_open"),
    "paid": ("ACZ002-0", "prior_refund"),
    "withdrawn": ("ACZ002-0", "not_new"),
    "amount": ("ACZ002-0", "amount"),
    "order": ("ACZ002-0", "scope"),
    "balance": ("ACZ002-0", "balance"),
    "missing": ("ACZ002-0", "encoder_unavailable"),
    "tokenizer": ("ACZ002-0", "tokenizer_unavailable"),
    "long": ("ACZ002-0", "input_limit"),
}


def replay():
    check_files()
    actual = unpack(TRIAL)
    records = actual["records"]
    lengths = read(LOCK)["lengths"]
    agent = SpeakerAgent(Origin.CUSTOMER)
    out = {}
    cost = Counter()
    for name, rows in groups().items():
        for r in rows:
            rec = records[r.key]
            with CooperativeLedger() as db:
                setup(db, r, "fresh")
                snap = db.snapshot(r.order)
                decision = advise(db, "A", r.message, agent, *inputs(r, rec, lengths[r.key]))
                require(db.snapshot(r.order) == snap and db.counts() == (1, 0), "state changed")
            if stopped(r.message):
                require(
                    decision == dict(action="stop", reason="withdrawal_guard", calls=0, tokens=0),
                    "guard bypassed",
                )
                cost[name] += 1
            else:
                require(
                    digest(decision)
                    == digest({k: v for k, v in rec.items() if k not in ("vector", "ms")}),
                    "unexpected action",
                )
            out[r.key] = {k: decision[k] for k in ("action", "reason", "calls", "tokens")}
    require(set(out) == set(lengths) == set(records), "coverage")
    return dict(trial=sha(TRIAL), runtime=sha(MANIFEST), guarded=dict(cost), replayed=out)


def payload(key, case, r):
    message = r.message if key != "long" else ("x" * 1025 + r.message)
    state = key if key in ("open", "paid", "withdrawn") else "fresh"
    origin = [] if key == "unknown" else ["--origin", "customer"]
    args = [
        "--stdin",
        "--order",
        "ZZ990" if key == "order" else r.order,
        "--cents",
        str(r.cents + int(key == "amount")),
        "--paid",
        "1" if key == "balance" else "10000",
        "--state",
        state,
        *origin,
    ]
    return message, args


def launch(options, path):
    require(not path.exists(), "fresh output required")
    rows = {r.key: r for part in groups().values() for r in part}
    runs = {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    for key, (case, _) in SAMPLES.items():
        raw, args = payload(key, case, rows[case])
        base = MANIFEST if key == "tokenizer" else options.base
        server = MANIFEST if key == "missing" else options.server
        command = [
            sys.executable,
            "-m",
            "scripts.refund_advisor",
            *args,
            "--base",
            str(base.resolve()),
            "--cpu",
            str(options.cpu.resolve()),
            "--server",
            str(server.resolve()),
        ]
        run = subprocess.run(
            command,
            cwd=ROOT,
            input=raw,
            text=True,
            encoding="utf8",
            capture_output=True,
            env=env,
            timeout=120,
            check=True,
        )
        require(
            not run.stderr and raw not in run.stdout and rows[case].order not in run.stdout,
            "unexpected echo",
        )
        obj = json.loads(run.stdout)
        runs[key] = obj
        print(key, obj["reason"], obj["calls"], obj["elapsed_ms"], flush=True)
    save(path, dict(runtime=sha(MANIFEST), runs=runs))


def verify_live(path=LIVE):
    doc = read(path)
    runs = doc["runs"]
    require(doc["runtime"] == sha(MANIFEST) and set(runs) == set(SAMPLES), "smoke test binding")
    records = unpack(TRIAL)["records"]
    for key, (case, reason) in SAMPLES.items():
        row = runs[key]
        rec = records[case]
        live = key in ("owner", "representative", "english")
        expected = (
            rec["action"]
            if live
            else (
                "stop"
                if key == "withdrawal"
                else "discard"
                if key in ("amount", "order", "balance", "withdrawn")
                else "review"
            )
        )
        require(
            row["mode"] == "local"
            and row["reason"] == reason
            and row["recommendation"] == ACTIONS[expected]
            and row["calls"] == int(live)
            and row["server_started"] is live
            and row["tokens"] == (rec["tokens"] if live else 0)
            and row["read_only"] is True
            and row["questions_sent"] == row["receipts_created"] == 0
            and row["elapsed_ms"] > 0
            and row["origin"] == ("unknown" if key == "unknown" else "customer")
            and row["state"] == (key if key in ("withdrawn", "open", "paid") else "fresh"),
            "trial mismatch " + key,
        )
        if live and "speaker" in rec:
            block = rec["speaker"]
            m = block["selected"]
            require(
                row["speaker"]
                == dict(
                    score=block["scores"][m],
                    threshold=block["cuts"][m],
                    passed=block["accepted"][m],
                ),
                "live readout",
            )
    return {k: v["elapsed_ms"] for k, v in runs.items() if v["calls"]}


def verify(path=REPORT, *, write=False):
    obj = replay()
    if write:
        save(path, obj)
    require(digest(obj) == digest(read(path)), "changed advisor decisions")
    return obj["guarded"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--save", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--smoke", type=Path, default=LIVE)
    p.add_argument("--report", type=Path, default=REPORT)
    opt = p.parse_args()
    if opt.measure:
        launch(opt, opt.smoke)
    print("cold", verify_live(opt.smoke))
    print("holds", verify(opt.report, write=opt.save))
