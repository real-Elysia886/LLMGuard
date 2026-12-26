"""Run a separate replication with its own manifests. No downloads or GPU use by default."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.qwen_base import BASE, sha, verify
from scripts.refund_data import ROOT
from scripts.refund_deploy import FROZEN, RESULT
from scripts.refund_eval import read, write
from scripts.refund_gguf import CPU, MODEL
from scripts.refund_q8 import SERVER
from scripts.refund_review import EDITED, LOCK, REPORT
from scripts.refund_trial import LOCK as CONTEXT
from scripts.refund_trial import REPORT as TRIAL


def differences(original, fresh):
    """Compare actions and routing separately from timing and floating-point drift."""
    if set(original) != set(fresh):
        raise ValueError("incomplete replication")
    return [
        key
        for key, row in original.items()
        if any(row[field] != fresh[key][field] for field in ("path", "keep", "calls", "tokens"))
    ]


def comparison(output, stage):
    original, fresh = read(ROOT / FROZEN), read(output / FROZEN)
    before, after = read(ROOT / CONTEXT)["model"], read(output / CONTEXT)["model"]
    previous, repeat = read(ROOT / TRIAL), read(output / TRIAL)
    prior, deploy = read(ROOT / RESULT), read(output / RESULT)
    batches = {
        **{"deploy_" + k: (v, deploy["live"][k]) for k, v in prior["live"].items()},
        **{k: (v, repeat["live"][k]) for k, v in previous["live"].items()},
        "regression": (previous["regression"], repeat["regression"]),
    }
    return dict(
        stage=stage,
        same_gguf=fresh["build"]["gguf"] == original["build"]["gguf"],
        same_cutoffs=fresh["screen"] == original["screen"] and before["screen"] == after["screen"],
        same_student=before["student"] == after["student"],
        compared=sum(len(a) for a, _ in batches.values()),
        changed={name: differences(a, b) for name, (a, b) in batches.items()},
        gate=repeat["summary"]["gate"],
    )


def commands(stage, base, server, cpu, run, output):
    options = ["--base", str(base), "--server", str(server), "--cpu", str(cpu)]
    if stage == "train":
        yield "refund_train", "--base", str(base)
        yield "refund_eval", "freeze"
        yield "refund_eval", "evaluate", "--base", str(base)
        yield ("refund_metrics",)
        yield "refund_train", "--matched-edits", "--base", str(base), "--output", str(run)
        yield "refund_review", "--freeze"
        yield "refund_review_eval", "--base", str(base)
        yield ("refund_review",)
    if stage != "score":
        yield "refund_gguf", "--base", str(base), "--run", str(run), "--output", str(cpu)
        yield "refund_q8", *options, "--run", str(run)
    yield "refund_deploy", "freeze", *options
    yield "refund_deploy", "evaluate", *options, "--raw-dir", str(output / CPU)
    yield ("refund_context",)
    yield "refund_trial", "freeze", *options
    yield "refund_trial", "evaluate", *options, "--raw-dir", str(output / CPU)
    yield "refund_report", "-o", str(output / "LLMGuard-Q8.html")


def resume_fit(output):
    """Only resume a converted, unfinished CPU fit bound to the archived experiment."""
    cpu = output / CPU
    if (cpu / "fit.json").exists() or (output / FROZEN).exists():
        raise FileExistsError("fit already finished")
    for path in (LOCK, REPORT):
        if sha(ROOT / path) != sha(output / path):
            raise ValueError("different training evidence")
    expected = read(ROOT / FROZEN)["build"]["gguf"]
    if read(cpu / "build.json")["gguf"] != expected or sha(cpu / MODEL) != expected:
        raise ValueError("different Q8 conversion")


def reproduce(stage, output, base, server, cpu, run, resume=False):
    output = output.resolve()
    base, server = base.resolve(), server.resolve()
    if not server.is_file():
        raise ValueError("supply a local llama-server")
    if resume and stage != "rebuild":
        raise ValueError("--resume-fit requires --stage rebuild")
    if resume:
        resume_fit(output)
    elif output.exists():
        raise FileExistsError("use a fresh output folder")
    if stage == "score":
        cpu = cpu.resolve()
        if not (cpu / "fit.json").is_file() or not (cpu / MODEL).is_file():
            raise FileNotFoundError("score requires prepared Q8 artifacts")
    else:
        verify(base)
        cpu = output / CPU
    run = output / EDITED if stage == "train" else run.resolve()
    if (
        stage == "rebuild"
        and sha(run / "adapter.safetensors") != read(ROOT / FROZEN)["build"]["adapter"]
    ):
        raise ValueError("rebuild requires the original local adapter")
    if not resume:
        (output / "evidence").mkdir(parents=True)
        (output / CPU).mkdir(parents=True)
        if stage != "train":
            for path in (LOCK, REPORT):
                shutil.copyfile(ROOT / path, output / path)
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for name, *args in commands(stage, base, server, cpu, run, output):
        if resume and name == "refund_gguf":
            continue
        print("Running", name, *args[:1], flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "scripts." + name, *args], cwd=output, env=env, check=True
        )
    result = comparison(output, stage)
    write(output / "comparison.json", result)
    print("Replication vs archived decisions", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--stage",
        choices=("score", "rebuild", "train"),
        default="score",
        help="score an existing CPU model, rebuild from local adapter, or retrain both GPU arms",
    )
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--server", type=Path, default=SERVER)
    p.add_argument("--cpu", type=Path, default=CPU)
    p.add_argument("--run", type=Path, default=EDITED)
    p.add_argument(
        "--resume-fit",
        action="store_true",
        help="reuse a completed conversion after an interrupted rebuild fit",
    )
    args = p.parse_args()
    reproduce(args.stage, args.output, args.base, args.server, args.cpu, args.run, args.resume_fit)
