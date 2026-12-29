"""Train a task-specific adapter on incomplete-request labels only, then export Q8."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_clarify_data import LABELS, cases
from scripts.refund_data import SEED
from scripts.refund_eval import read, write
from scripts.refund_gguf import merge
from scripts.utterance_features import fingerprint

TASK = Path("reports/clarify/task")


def inputs() -> tuple[list[str], list[int]]:
    train = cases("train")
    if len(train) != 288 or any(not c.key.startswith("train-") for c in train):
        raise ValueError("training partition mismatch")
    return [c.visible() for c in train], [1 if c.expected in LABELS else -1 for c in train]


def train(out: Path) -> None:
    from safetensors.torch import save_file

    from scripts.refund_encoder import (
        BATCH,
        CUT,
        LIMIT,
        RANK,
        Budget,
        Encoder,
        release_startup_pages,
    )
    from scripts.refund_train import EPOCHS, LR, cache, fit_head, optimize, vectors

    if out.exists():
        raise FileExistsError(out)
    texts, labels = inputs()
    budget = Budget()
    encoder = Encoder(BASE, budget)
    sanity = encoder.check()
    batches = cache(encoder, texts)
    matrix = vectors(encoder, batches)
    initial, _, _ = fit_head(matrix, labels, matrix)
    release_startup_pages()
    losses = optimize(encoder, batches, labels, initial)
    out.mkdir(parents=True)
    adapter = out / "adapter.safetensors"
    save_file(
        {k: v.detach().cpu() for k, v in encoder.trainable().items()},
        str(adapter),
        metadata={"base": REVISION},
    )
    record = dict(
        revision=REVISION,
        seed=SEED,
        limit=LIMIT,
        batch=BATCH,
        rank=RANK,
        first_layer=CUT,
        epochs=EPOCHS,
        lr=LR,
        trainable=sum(p.numel() for p in encoder.trainable().values()),
        train=len(labels),
        train_positive=labels.count(1),
        train_sha256=fingerprint(texts, labels, len(texts)),
        python=platform.python_version(),
        versions={
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
                "numpy",
                "gguf",
                "psutil",
                "nvidia-ml-py",
            )
        },
        prefix_tokens=sum(len(encoder.tokens(t)) for t in texts),
        adapter=sha(adapter),
        adapter_bytes=adapter.stat().st_size,
        loss=losses,
        sanity=sanity,
        budget=budget.report(),
    )
    write(out / "training.json", record)
    print(json.dumps(record))


def export(out: Path) -> None:
    record = read(out / "training.json")
    texts, labels = inputs()
    if record["train_sha256"] != fingerprint(texts, labels, len(texts)):
        raise ValueError("unexpected training data")
    lock = out / "merge-lock.json"
    # Match the pinned merge interface. This file is local to the new adapter.
    document = {"runs": {"edited": {"training": record}}}
    if lock.exists():
        if read(lock) != document:
            raise ValueError("merge lock drift")
    else:
        write(lock, document)
    merge(BASE, out, lock, out / "cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "export"))
    parser.add_argument("--output", type=Path, default=TASK)
    args = parser.parse_args()
    (train if args.mode == "train" else export)(args.output)
