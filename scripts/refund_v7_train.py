"""Independent LoRA replicas for compact replies, trained without development or test labels."""

from __future__ import annotations

import argparse
import platform
import random
from importlib.metadata import version
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_clarify_collect import ROOT, check, digest
from scripts.refund_eval import read, write
from scripts.refund_gguf import merge
from scripts.refund_v7_data import SEEDS, compact, samples

OUT = ROOT / "reports/next-v1/final-models"
PLAN = ROOT / "docs/refund-v7-plan.md"


def inputs(seed):
    check(seed in SEEDS, "unknown training seed")
    # This is the only partition opened by training. Each batch mixes languages and labels.
    pairs = [(compact(v), 1 if k.endswith("-chosen") else -1) for k, v in samples("train").items()]
    random.Random(seed).shuffle(pairs)
    x, y = zip(*pairs, strict=True)
    check(len(set(x)) == len(y) == 216 and sum(y) == 0, "training scope")
    return list(x), list(y)


def binding(seed):
    return dict(
        seed=seed,
        revision=REVISION,
        data=digest(inputs(seed)),
        plan=sha(PLAN),
        trainer=sha(Path(__file__)),
        generator=sha(ROOT / "scripts/refund_v7_data.py"),
        optimizer=sha(ROOT / "scripts/refund_train.py"),
        encoder=sha(ROOT / "scripts/refund_encoder.py"),
    )


def train(folder, seed):
    import torch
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
    texts, labels = inputs(seed)
    budget = Budget()
    encoder = Encoder(BASE, budget)
    sanity = encoder.check()
    batches = cache(encoder, texts)
    x = vectors(encoder, batches)
    head, _, _ = fit_head(x, labels, x)
    release_startup_pages()
    torch.manual_seed(seed)
    losses = optimize(encoder, batches, labels, head)
    folder.mkdir(parents=True)
    adapter = folder / "adapter.safetensors"
    params = {k: v.detach().cpu() for k, v in encoder.trainable().items()}
    save_file(params, str(adapter), metadata={"base": REVISION})
    record = dict(
        **binding(seed),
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
    print(seed, losses, record["budget"], flush=True)


def export(folder, seed):
    record = read(folder / "training.json")
    check(all(record[k] == v for k, v in binding(seed).items()), "changed training inputs")
    manifest = {"runs": {"edited": {"training": record}}}
    lock = folder / "merge.json"
    if not lock.exists():
        write(lock, manifest)
    check(read(lock) == manifest, "training binding")
    merge(BASE, folder, lock, folder / "cpu")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "export"))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--folder", type=Path, default=OUT)
    args = p.parse_args()
    (train if args.phase == "train" else export)(args.folder / str(args.seed), args.seed)
