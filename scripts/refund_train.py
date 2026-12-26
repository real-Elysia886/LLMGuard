"""Train only from historical fit, new train and new calibration rows. Never open test files."""

from __future__ import annotations

import argparse
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_data import SEED, rows, training
from scripts.refund_encoder import BATCH, CUT, LIMIT, RANK, Budget, Encoder, release_startup_pages
from scripts.refund_metrics import ARMS, calibrate, counts
from scripts.refund_student import ridge, score, students
from scripts.utterance_features import fingerprint

# Import the encoder first to apply numerical thread limits before BLAS loads.
import numpy as np  # isort: skip
import torch  # isort: skip
from safetensors.torch import save_file  # isort: skip
from torch.nn import functional as F  # isort: skip

EPOCHS = 4
LR = 0.001
OUT = Path("reports/specialize/run")


def save_json(path, obj):
    with path.open("x", encoding="utf8") as dst:
        json.dump(obj, dst, ensure_ascii=False, allow_nan=False, indent=2)
        dst.write("\n")


def cache(encoder, texts):
    tokens = [encoder.tokens(t) for t in texts]
    if not all(tokens):
        raise ValueError("training or calibration message exceeds input budget")
    return [encoder.prefix(tokens[i : i + BATCH]) for i in range(0, len(tokens), BATCH)]


@torch.no_grad()
def vectors(encoder, batches):
    outputs = []
    for h, sizes in batches:
        encoder.budget.check()
        outputs.append(encoder.finish(h, sizes).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def fit_head(features, labels, calibration):
    w, b = ridge(features, np.asarray(labels, dtype=np.float64))
    return {"w": w.tolist(), "b": float(b)}, (calibration @ w + b).tolist(), features @ w + b


def optimize(encoder, batches, labels, head):
    """Gradient steps on the low-rank factors only, using a frozen ridge readout."""
    encoder.adapt()
    params = list(encoder.trainable().values())
    if sum(p.numel() for p in params) != 81920:
        raise ValueError("unexpected number of trainable parameters")
    y = torch.tensor(labels, device="cuda", dtype=torch.float32)
    w = torch.tensor(head["w"], device="cuda")
    initial = [torch.zeros_like(p) for p in params]
    variance = [torch.zeros_like(p) for p in params]
    order = list(range(len(batches)))
    rng = random.Random(SEED)
    step = 0
    losses = []
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        total = 0.0
        for i in order:
            encoder.budget.check()
            h, lengths = batches[i]
            value = encoder.finish(h, lengths) @ w + head["b"]
            target = y[i * BATCH : i * BATCH + len(lengths)]
            loss = F.softplus(-4.0 * value * target).mean()
            if not torch.isfinite(loss).item():
                raise ValueError("nonfinite loss")
            total += loss.item() * len(lengths)
            loss.backward()
            step += 1
            # Adam on 16 factor matrices, without importing the optimizer compiler stack.
            with torch.no_grad():
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                for p, m, v in zip(params, initial, variance, strict=True):
                    m.lerp_(p.grad, 0.1)
                    v.mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                    denom = (v / (1 - 0.999**step)).sqrt().add_(1e-8)
                    p.addcdiv_(m, denom, value=-LR / (1 - 0.9**step))
                    p.grad = None
        losses.append(round(total / len(y), 7))
        print("epoch", epoch + 1, losses[-1], encoder.budget.report(), flush=True)
    return losses


def train(base, output, augment=False):
    if output.exists():
        raise FileExistsError("choose a new output path")
    budget = Budget()
    encoder = Encoder(base, budget)
    sanity = encoder.check()
    print("loaded", sanity, budget.report(), flush=True)
    texts, labels = training(augment)
    dev = [r for r in rows("dev") if r.route()[0] != "host"]
    targets = [r.gold for r in dev]
    batches = cache(encoder, texts)
    dev_cache = cache(encoder, [r.text for r in dev])
    print("cached", len(texts), len(dev), budget.report(), flush=True)
    baseline, before, _ = fit_head(vectors(encoder, batches), labels, vectors(encoder, dev_cache))
    release_startup_pages()
    loss = optimize(encoder, batches, labels, baseline)
    adapted, after, teacher = fit_head(
        vectors(encoder, batches), labels, vectors(encoder, dev_cache)
    )
    del batches, dev_cache
    heads = students(texts, labels, teacher)
    scores = {
        "frozen": before,
        "lora": after,
        **{name: [score(head, r.text) for r in dev] for name, head in heads.items()},
    }
    thresholds = {name: calibrate(scores[name], targets) for name in ARMS}
    cal = {r.key: {name: scores[name][i] for name in ARMS} for i, r in enumerate(dev)}
    metrics = {
        name: counts([(r.gold, cal[r.key][name] >= thresholds[name]) for r in dev]) for name in ARMS
    }
    budget.check()
    output.mkdir(parents=True)
    adapter = output / "adapter.safetensors"
    save_file(
        {k: v.detach().cpu() for k, v in encoder.trainable().items()},
        str(adapter),
        metadata={"base": REVISION},
    )
    save_json(output / "heads.json", {"frozen": baseline, "lora": adapted, **heads})
    report = {
        "revision": REVISION,
        "seed": SEED,
        "limit": LIMIT,
        "batch": BATCH,
        "rank": RANK,
        "first_layer": CUT,
        "epochs": EPOCHS,
        "lr": LR,
        "trainable": sum(p.numel() for p in encoder.trainable().values()),
        "train": len(labels),
        "train_positive": labels.count(1),
        "dev_candidates": len(dev),
        "train_sha256": fingerprint(texts, labels, len(texts)),
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
                "numpy",
                "psutil",
                "nvidia-ml-py",
            )
        },
        "prefix_tokens": sum(len(encoder.tokens(t)) for t in texts),
        "adapter": sha(adapter),
        "heads": sha(output / "heads.json"),
        "adapter_bytes": adapter.stat().st_size,
        "loss": loss,
        "sanity": sanity,
        "budget": budget.report(),
        "calibration_metrics": metrics,
        "thresholds": thresholds,
    }
    if augment:
        report["augmentation"] = "matched_edits"
    save_json(output / "calibration.json", cal)
    report["calibration"] = sha(output / "calibration.json")
    save_json(output / "training.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--matched-edits", action="store_true")
    args = parser.parse_args()
    train(args.base, args.output, args.matched_edits)
