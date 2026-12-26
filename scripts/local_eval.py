"""Run paired CPU experiments against an already downloaded llama.cpp and GGUF."""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from pathlib import Path

from llmguard.compact import MAX_TOKENS
from llmguard.contrast import INTENT_MODES, INTENT_SPLITS, OFFLINE_INTENT, evaluate_intent
from llmguard.planner import MODES, SPLITS, experiment
from llmguard.probe import ENCODERS, MODEL, WEIGHT_ID, head
from llmguard.runtime import inference
from llmguard.samples import dataset_sha256
from llmguard.serde import dump, write
from llmguard.verify import verify


def evaluate(
    executable: Path,
    weights: Path,
    output: Path,
    alias: str,
    threads: int = 6,
    modes: tuple[str, ...] = MODES,
    split: str = "dev",
) -> None:
    intent = split in INTENT_SPLITS
    if (
        not modes
        or not set(modes) <= set(INTENT_MODES if intent else MODES)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("choose distinct modes matching the requested split")
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with weights.open("rb") as data:
        for chunk in iter(lambda: data.read(1048576), b""):
            digest.update(chunk)
    pool = None
    if set(ENCODERS).intersection(modes):
        if digest.hexdigest() != WEIGHT_ID or alias != MODEL:
            raise ValueError("the readout needs the pinned Qwen2.5 0.5B Q4_K_M model")
        if set(modes) - set(OFFLINE_INTENT) - set(ENCODERS):
            raise ValueError("run the embedding server separately from the chat modes")
        pool = head()["pooling"]
    with inference(
        executable,
        weights,
        alias=alias,
        threads=threads,
        pooling=pool,
        log_path=output / "server.log",
    ) as provider:
        print("Model loaded", digest.hexdigest(), flush=True)
        manifest = {
            "python": sys.version.split()[0],
            "platform": platform.system(),
            "architecture": platform.machine(),
            "weights_sha256": digest.hexdigest(),
            "server_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
            "temperature": 0,
            "seed": 42,
            "threads": threads,
            "context": 2048,
            "max_tokens": {
                m: 0
                if m in (*OFFLINE_INTENT, *ENCODERS)
                else MAX_TOKENS
                if m
                in (
                    "intent-compact",
                    "intent-tiny",
                    "intent-bounded",
                    "intent-prefix",
                    "intent-focus",
                )
                else 96
                for m in modes
            },
            "split": split,
            "pooling": pool,
            "max_steps": 1 if intent else 4,
            "dataset_sha256": dataset_sha256(split),
            "runtime_files": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(executable.parent.iterdir())
                if f.is_file() and f.suffix.lower() in {".dll", ".so", ".dylib"}
            },
            "modes": list(modes),
            "model": alias,
            "gpu_layers": 0,
            "parallel": 1,
        }
        write(output / "environment.json", dump(manifest))
        for name in modes:
            report = (
                evaluate_intent(name, provider, model=alias, split=split)
                if intent
                else experiment(provider, model=alias, mode=name, split=split)
            )
            verify(report)
            write(output / (name + ".json"), dump(report))
            print(name, report["metrics"], flush=True)
            if report["metrics"]["provider_errors"]:
                print(
                    "One or more generation failures counted. Keeping those tasks.",
                    flush=True,
                )
    print("Stopped local server", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--alias", help="Model name, defaults to the GGUF filename stem.")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=MODES + INTENT_MODES,
    )
    p.add_argument("--split", choices=[*SPLITS, *INTENT_SPLITS], default="dev")
    args = p.parse_args()
    evaluate(
        args.server,
        args.weights,
        args.output,
        args.alias or args.weights.stem,
        args.threads,
        tuple(
            args.modes
            or (
                [m for m in INTENT_MODES if m not in ENCODERS]
                if args.split in INTENT_SPLITS
                else MODES
            )
        ),
        args.split,
    )
