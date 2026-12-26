"""Pinned public data, deterministic splits and one-pass local feature extraction.

Optional experiment tooling. Only the dataset fetch command uses the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import requests

from llmguard.runtime import inference
from llmguard.serde import dump, parse, write
from llmguard.triage import DIGESTS, ENCODERS, N_CLASSES, REVISION, TOTAL, TRAIN, normalized

ORIGIN = f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{REVISION}/data/"
NAMES = {part: part + "-00000-of-00001.parquet" for part in DIGESTS}


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for part, name in NAMES.items():
        path = directory / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == DIGESTS[part]:
            continue
        response = requests.get(ORIGIN + name, timeout=60)
        response.raise_for_status()
        data = response.content
        if hashlib.sha256(data).hexdigest() != DIGESTS[part]:
            raise ValueError("unexpected public file digest")
        with path.open("xb") as f:
            f.write(data)


def load(directory: Path) -> tuple[list[str], np.ndarray, list[str]]:
    texts = []
    labels = []
    for part, name in NAMES.items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[part]:
            raise ValueError(f"unexpected {part} bytes")
        table = pq.read_table(path, columns=["text", "label"])
        meta = json.loads(table.schema.metadata[b"huggingface"])
        names = meta["info"]["features"]["label"]["names"]
        if len(names) != N_CLASSES or names[52] != "request_refund":
            raise ValueError("wrong label map")
        texts.extend(table.column("text").to_pylist())
        labels.extend(table.column("label").to_pylist())
        if len(texts) != (TRAIN if part == "train" else TOTAL):
            raise ValueError("wrong split size")
    if set(texts[:TRAIN]) & set(texts[TRAIN:]):
        raise ValueError("overlap between official splits")
    return texts, np.array(labels, dtype=np.int64), names


def extract(
    directory: Path, server: Path, weights: Path, out: Path, threads: int, pooling: str | None
) -> None:
    texts, _, _ = load(directory)
    h = hashlib.sha256()
    with weights.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    spec = ENCODERS.get(h.hexdigest())
    if spec is None or pooling is not None and pooling != spec.pooling:
        raise ValueError("expected pinned weights with matching pooling")
    out.mkdir(parents=True, exist_ok=False)
    params: dict[str, Any] = {
        "dataset": DIGESTS,
        "weights": h.hexdigest(),
        "pooling": spec.pooling,
        "dimensions": spec.dimensions,
        "llama_server": hashlib.sha256(server.read_bytes()).hexdigest(),
        "threads": threads,
        "template": "newline-v1",
    }
    write(out / "params.json", dump(params))
    vectors = np.empty((TOTAL, spec.dimensions), dtype=np.float32)
    ms = np.zeros(TOTAL, dtype=np.float64)
    tokens = np.zeros(TOTAL, dtype=np.int32)
    with inference(
        server,
        weights,
        alias=spec.model,
        threads=threads,
        pooling=spec.pooling,
        log_path=out / "server.log",
    ) as provider:
        for i, s in enumerate(texts):
            t = time.perf_counter()
            raw, n = provider.embed(s + chr(10))
            ms[i] = round(1000 * (time.perf_counter() - t), 3)
            tokens[i] = n
            vectors[i] = normalized(raw, spec.dimensions)
            if (i + 1) % 1000 == 0 or (i + 1) in (TRAIN, TOTAL):
                print(
                    i + 1, "rows,", round(float(ms[: i + 1].sum() / 1000), 2), "seconds", flush=True
                )
                np.savez(
                    out / "progress.npz",
                    vectors=vectors[: i + 1],
                    ms=ms[: i + 1],
                    tokens=tokens[: i + 1],
                )
    (out / "progress.npz").rename(out / "features.npz")
    print("Done", out, flush=True)


def features(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg = parse((directory / "params.json").read_text(encoding="utf8"))
    spec = ENCODERS[cfg["weights"]]
    if (
        cfg["pooling"] != spec.pooling
        or cfg["dimensions"] != spec.dimensions
        or cfg["dataset"] != DIGESTS
        or cfg["template"] != "newline-v1"
    ):
        raise ValueError("unexpected cache")
    with np.load(directory / "features.npz", allow_pickle=False) as f:
        x, ms, tokens = f["vectors"], f["ms"], f["tokens"]
    if (
        x.shape != (TOTAL, spec.dimensions)
        or ms.shape != (TOTAL,)
        or tokens.shape != (TOTAL,)
        or not (tokens > 0).all()
    ):
        raise ValueError("incomplete cache")
    return x.astype(np.float64), ms, tokens


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download and verify only the two pinned BANKING77 files.",
    )
    p.add_argument("--server", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--pooling", choices=["mean", "cls"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.fetch:
        fetch(args.data)
    if args.server and args.weights and args.output:
        extract(args.data, args.server, args.weights, args.output, args.threads, args.pooling)
    elif args.server or args.weights or args.output:
        p.error("Supply --output, --server and --weights together")
    else:
        print(len(load(args.data)[0]), "verified rows")
