"""Fit the third adapter on binary clarification labels. No inference on held messages."""

from __future__ import annotations

import argparse
import platform
from importlib.metadata import version
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_clarify_collect import ROOT, check, digest
from scripts.refund_clarify_data import LABELS
from scripts.refund_clarify_roles import split_rows
from scripts.refund_data import SEED
from scripts.refund_eval import read, write
from scripts.refund_gguf import merge

TARGET = ROOT / "reports/clarify/roles"
PLAN = ROOT / "docs/refund-clarify-roles-plan.md"


def inputs() -> tuple[list[str], list[int]]:
    records = split_rows("train")
    check(
        len(records) == 576 and all(c.key.startswith(("train-", "role-train-")) for c in records),
        "split",
    )
    return [c.visible() for c in records], [1 if c.expected in LABELS else -1 for c in records]


def fit(out: Path) -> None:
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
    x = vectors(encoder, batches)
    initial, _, _ = fit_head(x, labels, x)
    release_startup_pages()
    losses = optimize(encoder, batches, labels, initial)
    out.mkdir(parents=True)
    adapter = out / "adapter.safetensors"
    factors = {k: v.detach().cpu() for k, v in encoder.trainable().items()}
    save_file(factors, str(adapter), metadata={"base": REVISION})
    record = dict(
        revision=REVISION,
        seed=SEED,
        limit=LIMIT,
        batch=BATCH,
        rank=RANK,
        first_layer=CUT,
        epochs=EPOCHS,
        lr=LR,
        trainable=sum(t.numel() for t in factors.values()),
        train=len(texts),
        positive=labels.count(1),
        data=digest([texts, labels]),
        plan=sha(PLAN),
        source=sha(Path(__file__)),
        python=platform.python_version(),
        versions={
            k: version(k)
            for k in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "gguf")
        },
        adapter=sha(adapter),
        size=adapter.stat().st_size,
        loss=losses,
        sanity=sanity,
        budget=budget.report(),
    )
    write(out / "training.json", record)
    print(record)


def export(out: Path) -> None:
    record = read(out / "training.json")
    check(
        record["data"] == digest(inputs())
        and record["plan"] == sha(PLAN)
        and record["source"] == sha(Path(__file__)),
        "training drift",
    )
    lock = out / "merge.json"
    manifest = {"runs": {"edited": {"training": record}}}
    if not lock.exists():
        write(lock, manifest)
    check(read(lock) == manifest, "manifest mismatch")
    merge(BASE, out, lock, out / "cpu")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "export"))
    p.add_argument("--output", type=Path, default=TARGET)
    args = p.parse_args()
    (fit if args.mode == "train" else export)(args.output)
