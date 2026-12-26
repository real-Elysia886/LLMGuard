"""Optional regeneration of redacted train/dev embeddings, never test inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from llmguard.contrast import examples
from llmguard.probe import MODEL, WEIGHT_ID, encode
from llmguard.provenance import file_sha256
from llmguard.runtime import inference
from llmguard.utterance import CALIBRATION, TRAIN_SPLITS, mask


def pairs(split: str) -> list[tuple[str, int]]:
    return [
        (mask(x.text), 1 if x.expected and x.expected.tool == "refund" else -1)
        for x in examples(split)
    ]


def corpus() -> tuple[list[str], list[int], int]:
    by_text: dict[str, set[int]] = {}
    for split in TRAIN_SPLITS:
        for text, label in pairs(split):
            by_text.setdefault(text, set()).add(label)
    # Exclude identical masked examples across the calibration boundary from fit.
    dev = pairs(CALIBRATION)
    excluded = {t.casefold() for t, _ in dev + pairs("release")}
    train = [
        (t, next(iter(ys)))
        for t, ys in by_text.items()
        if len(ys) == 1 and t.casefold() not in excluded
    ]
    return [s for s, _ in train + dev], [y for _, y in train + dev], len(train)


def fingerprint(texts: list[str], y: list[int], n: int) -> str:
    return hashlib.sha256(
        json.dumps([texts, y, n], separators=(",", ":")).encode("utf8")
    ).hexdigest()


def collect(server: Path, weights: Path, directory: Path, threads: int) -> None:
    if file_sha256(weights) != WEIGHT_ID:
        raise ValueError("expected pinned Qwen2.5 0.5B file")
    directory.mkdir(parents=True, exist_ok=False)
    texts, y, n = corpus()
    print(n, "fit", len(texts) - n, "calibration", flush=True)
    with inference(
        server,
        weights,
        alias=MODEL,
        threads=threads,
        pooling="mean",
        log_path=directory / "server.log",
    ) as provider:
        vectors = [encode(provider.embed(text + "\n")[0]) for text in texts]
    obj = {
        "schema": "llmguard.sentences.v1",
        "corpus": fingerprint(texts, y, n),
        "weights_sha256": WEIGHT_ID,
        "server_sha256": file_sha256(server),
        "threads": threads,
        "pooling": "mean",
        "vectors": vectors,
    }
    with (directory / "utterance-features.json.gz").open("xb") as out:
        out.write(gzip.compress(json.dumps(obj, separators=(",", ":")).encode("utf8"), mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    collect(args.server, args.weights, args.output, args.threads)
