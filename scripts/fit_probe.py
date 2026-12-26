"""Fit a linear head from pinned synthetic fragments or previously saved vectors."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path
from typing import Any

from llmguard.fitting import corpus, fit, training_vectors
from llmguard.probe import MODEL, WEIGHT_ID, encode
from llmguard.runtime import inference
from llmguard.serde import dump, write


def collect(server: Path, weights: Path, output: Path, threads: int) -> dict[str, Any]:
    with weights.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != WEIGHT_ID:
            raise ValueError("the probe is bound to Qwen2.5 0.5B Instruct Q4_K_M")
    texts = [s for section in corpus().values() for pair in section for s in pair]
    data: dict[str, Any] = {
        "schema": "llmguard.features.v1",
        "weights_sha256": WEIGHT_ID,
        "server_sha256": hashlib.sha256(server.read_bytes()).hexdigest(),
        "threads": threads,
        "corpus_sha256": hashlib.sha256(dump(corpus()).encode()).hexdigest(),
        "texts": texts,
    }
    for pool in ("mean", "last"):
        with inference(
            server,
            weights,
            alias=MODEL,
            threads=threads,
            pooling=pool,
            log_path=output / f"{pool}.log",
        ) as provider:
            data[pool] = [encode(provider.embed(s + chr(10))[0]) for s in texts]
            print(f"{pool}: {len(texts)} feature vectors", flush=True)
    raw = gzip.compress(dump(data).encode(), mtime=0)
    with (output / "features.json.gz").open("xb") as f:
        f.write(raw)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--server", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    if bool(args.server) != bool(args.weights):
        p.error("--server and --weights must be supplied together")
    args.output.mkdir(parents=True, exist_ok=False)
    records = (
        collect(args.server, args.weights, args.output, args.threads)
        if args.server
        else training_vectors()
    )
    result = fit(records)
    write(args.output / "probe.json", dump(result))
    print(result["pooling"], result["validation"])
