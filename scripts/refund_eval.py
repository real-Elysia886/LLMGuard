"""Lock a trained run before evaluation. Emit predictions without making any tool calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha
from scripts.refund_data import SEED, audit, rows, training
from scripts.refund_metrics import ARMS, calibrate, recompute
from scripts.refund_student import score
from scripts.utterance_features import fingerprint

OUT = Path("reports/specialize/run")
LOCK = Path("evidence/refund-lock.json")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as dst:
        json.dump(obj, dst, indent=2, allow_nan=False)
        dst.write("\n")


def manifest(root):
    report = read(root / "training.json")
    if report["revision"] != REVISION or report["seed"] != SEED:
        raise ValueError("unexpected training configuration")
    for key, name in (
        ("heads", "heads.json"),
        ("adapter", "adapter.safetensors"),
        ("calibration", "calibration.json"),
    ):
        if report[key] != sha(root / name):
            raise ValueError(f"artifact mismatch: {name}")
    texts, labels = training(report.get("augmentation") == "matched_edits")
    if report["train_sha256"] != fingerprint(texts, labels, len(texts)):
        raise ValueError("fit data changed")
    cal = read(root / "calibration.json")
    dev = [r for r in rows("dev") if r.route()[0] != "host"]
    for arm in ARMS:
        if report["thresholds"][arm] != calibrate(
            [cal[r.key][arm] for r in dev], [r.gold for r in dev]
        ):
            raise ValueError("calibration changed")
    return {"schema": "llmguard.refund.v1", "data": audit(), "training": report}


def install(encoder, path):
    import torch
    from safetensors import safe_open

    if not encoder.adapters:
        encoder.adapt()
    variables = encoder.trainable()
    with safe_open(path, framework="pt", device="cpu") as stored, torch.no_grad():
        if stored.metadata() != {"base": REVISION} or set(stored.keys()) != set(variables):
            raise ValueError("unexpected adapter")
        for key, param in variables.items():
            value = stored.get_tensor(key)
            if (
                value.dtype != param.dtype
                or value.shape != param.shape
                or not torch.isfinite(value).all()
            ):
                raise ValueError("invalid factor")
            param.copy_(value)


def evaluate(root, lock, base, output):
    if output.exists():
        raise FileExistsError("choose an unused output path")
    snapshot = read(lock)
    if manifest(root) != snapshot:
        raise ValueError("training run or data changed after lock")

    from scripts.refund_encoder import Budget, Encoder

    import numpy as np  # isort: skip
    import torch  # isort: skip

    budget = Budget()
    model = Encoder(base, budget)
    check = model.check()
    heads = read(root / "heads.json")
    cal = read(root / "calibration.json")
    scores = {}
    tokens = {}
    checks = {}
    with torch.no_grad():
        for split in ("dev", "test", "stress"):
            scores[split] = {}
            tokens[split] = {}
            for row in rows(split):
                scores[split][row.key] = {}
                if row.route()[0] == "host":
                    continue
                tokens[split][row.key] = model.tokens(row.text)
                for name in ("hard", "distilled"):
                    scores[split][row.key][name] = score(heads[name], row.text)
        for arm in ("frozen", "lora"):
            if arm == "lora":
                install(model, root / "adapter.safetensors")
                checks["adapted"] = model.check()
            head = heads[arm]
            for split, batch in tokens.items():
                for key, ids in batch.items():
                    value = None
                    if ids:
                        vector = model.finish(*model.prefix([ids]))[0].double().cpu().numpy()
                        value = float(vector @ np.asarray(head["w"]) + head["b"])
                    scores[split][key][arm] = value
    dev = scores.pop("dev")
    checks["frozen"] = check
    thresholds = snapshot["training"]["thresholds"]
    checks["dev_single_vs_batch"] = {
        a: {
            "max_abs": max(abs(dev[k][a] - item[a]) for k, item in cal.items()),
            "flips": sum(
                (dev[k][a] >= thresholds[a]) != (item[a] >= thresholds[a])
                for k, item in cal.items()
            ),
        }
        for a in ARMS
    }
    obj = {
        "schema": snapshot["schema"],
        "data": snapshot["data"],
        "thresholds": thresholds,
        "calibration": cal,
        "scores": scores,
        "checks": checks,
        "budget": budget.report(),
        "lengths": {s: {key: len(ids) for key, ids in tokens[s].items()} for s in scores},
        "artifacts": {k: snapshot["training"][k] for k in ("heads", "adapter", "revision")},
    }
    obj.update(recompute(obj))
    write(output, obj)
    print(obj["checks"], obj["budget"], obj["gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=Path("evidence/refund-pilot.json"))
    args = parser.parse_args()
    if args.stage == "freeze":
        write(args.lock, manifest(args.run))
        print("Frozen", args.lock)
    else:
        evaluate(args.run, args.lock, args.base, args.output)
