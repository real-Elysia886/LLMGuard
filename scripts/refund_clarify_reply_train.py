"""Train an independent short-answer adapter, without reading development or held replies."""

from __future__ import annotations

import argparse
import platform
from importlib.metadata import version
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_clarify_collect import ROOT, check, digest
from scripts.refund_clarify_reply_data import branches
from scripts.refund_data import SEED
from scripts.refund_eval import read, write
from scripts.refund_gguf import merge

OUT = ROOT / "reports/clarify/reply"
PLAN = ROOT / "docs/refund-clarify-reply-plan.md"


def inputs() -> tuple[list[str], list[int]]:
    texts, labels = [], []
    for c in branches("train"):
        text = c.visible()
        if text is not None:
            texts.append(text)
            labels.append(1 if c.positive else -1)
    check(len(texts) == 144 and sum(labels) == 0, "training partition")
    return texts, labels


def binding() -> dict[str, str]:
    return dict(
        data=digest(inputs()), plan=sha(PLAN), source=sha(Path(__file__)), revision=REVISION
    )


def fit(folder: Path) -> None:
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

    if folder.exists():
        raise FileExistsError(folder)
    texts, labels = inputs()
    budget = Budget()
    encoder = Encoder(BASE, budget)
    sanity = encoder.check()
    batches = cache(encoder, texts)
    x = vectors(encoder, batches)
    head, _, _ = fit_head(x, labels, x)
    release_startup_pages()
    losses = optimize(encoder, batches, labels, head)
    folder.mkdir(parents=True)
    adapter = folder / "adapter.safetensors"
    params = {k: v.detach().cpu() for k, v in encoder.trainable().items()}
    save_file(params, str(adapter), metadata={"base": REVISION})
    record = dict(
        **binding(),
        seed=SEED,
        batch=BATCH,
        rank=RANK,
        limit=LIMIT,
        first_layer=CUT,
        epochs=EPOCHS,
        lr=LR,
        trainable=sum(t.numel() for t in params.values()),
        train=len(texts),
        positive=labels.count(1),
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
    write(folder / "training.json", record)
    print(record)


def export(folder: Path) -> None:
    record = read(folder / "training.json")
    check(all(record[k] == v for k, v in binding().items()), "training changed")
    manifest = {"runs": {"edited": {"training": record}}}
    lock = folder / "merge.json"
    if not lock.exists():
        write(lock, manifest)
    check(read(lock) == manifest, "model binding")
    merge(BASE, folder, lock, folder / "cpu")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "export"))
    p.add_argument("--folder", type=Path, default=OUT)
    args = p.parse_args()
    (fit if args.phase == "train" else export)(args.folder)
