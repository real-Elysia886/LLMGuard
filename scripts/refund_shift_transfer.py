"""Collect masked inputs once with the deployment encoder and fit small transfer heads."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import os
import time
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import CLASSES, DATA, fingerprint
from scripts.refund_shift_fit import CONFIG as LOCAL_CONFIG
from scripts.refund_shift_fit import PACK, Semantic, encoder_for
from scripts.refund_shift_fit import VECTORS as LOCAL_VECTORS
from scripts.refund_shift_fit import vectors as local_vectors
from scripts.refund_transfer_data import RAW, SOURCE, prepare, save, training

VECTORS = DATA / "refund-transfer-vectors.bin.gz"
CONFIG = DATA / "refund-transfer-vectors.json"
PARTIAL = Path("reports/iteration02/transfer-v2.jsonl")
MODEL = DATA / "refund-transfer-heads.json"
BINARY = DATA / "refund-transfer-binary.json"
GRID = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)


def inventory():
    parts = training()
    cases = [r for part in parts for r in part]
    return cases, dict(
        schema="llmguard.shift.transfer.vectors.v2",
        source_sha256=sha(SOURCE),
        deployment=sha(FROZEN),
        rows=list(map(len, parts)),
        data=fingerprint(cases),
    )


def collect(args: argparse.Namespace) -> None:
    cases, meta = inventory()
    if args.vectors.exists() or args.config.exists():
        raise FileExistsError("choose fresh vector targets")
    args.partial.parent.mkdir(parents=True, exist_ok=True)
    if not args.partial.exists():
        args.partial.write_text(json.dumps(meta) + "\n", encoding="ascii")
    lines = args.partial.read_text(encoding="ascii").splitlines()
    if json.loads(lines[0]) != meta or len(lines) > len(cases) + 1:
        raise ValueError("different transfer vector cache")
    data = bytearray()
    with encoder_for(args.cpu, args.base, args.server) as (enc, _):
        with args.partial.open("a", encoding="ascii") as out:
            for i, case in enumerate(cases):
                ids = enc.tokens(case.text)
                if not ids or len(ids) > 128:
                    raise ValueError(f"invalid transfer length {case.key}")
                if i < len(lines) - 1:
                    item = json.loads(lines[i + 1])
                    raw = base64.b64decode(item["v"], validate=True)
                    v = PACK.unpack(raw)
                    if item["key"] != case.key or item["n"] != len(ids):
                        raise ValueError("invalid cached transfer row")
                else:
                    start = time.perf_counter()
                    v = enc.embed(ids)
                    raw = PACK.pack(*v)
                    item = dict(
                        key=case.key,
                        n=len(ids),
                        ms=round((time.perf_counter() - start) * 1000, 3),
                        v=base64.b64encode(raw).decode("ascii"),
                    )
                    print(json.dumps(item), file=out, flush=True)
                if len(raw) != PACK.size or not math.isclose(
                    math.hypot(*v), 1, rel_tol=0, abs_tol=1e-4
                ):
                    raise ValueError("invalid transfer vector")
                data.extend(raw)
                if i % 100 == 0:
                    print(
                        "Vectors", i + 1, "free MiB", enc.stats["minimum_available_mib"], flush=True
                    )
        stats = enc.stats
    with args.vectors.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
            out.write(data)
    records = [json.loads(x) for x in args.partial.read_text(encoding="ascii").splitlines()[1:]]
    save(
        args.config,
        dict(
            source=meta,
            sha256=sha(args.vectors),
            runtime=stats,
            records=[{k: v for k, v in r.items() if k != "v"} for r in records],
        ),
    )
    print("Saved", len(records), stats)


def vectors(path=VECTORS, config=CONFIG):
    rows, meta = inventory()
    header = read(config)
    stats = header["runtime"]
    if (
        header["source"] != meta
        or sha(path) != header["sha256"]
        or stats["threads"] != 2
        or stats["minimum_available_mib"] < 1024
        or any(stats[k] != read(FROZEN)["runtime"][k] for k in ("server", "tokenizers"))
    ):
        raise ValueError("changed transfer vectors")
    with gzip.open(path, "rb") as f:
        data = f.read((len(rows) + 1) * PACK.size)
    values = list(PACK.iter_unpack(data))
    for v, r, item in zip(values, rows, header["records"], strict=True):
        if (
            not abs(math.hypot(*v) - 1) < 1e-4
            or r.key != item["key"]
            or not 1 <= item["n"] <= 128
            or not 0 < item["ms"] < math.inf
        ):
            raise ValueError("invalid transfer vector or metadata")
    return rows, values, header


def weighted(x, y, weight):
    """Weighted primal ridge. Center first to leave the intercept unpenalized."""
    import numpy as np

    if (
        weight.shape != (len(x),)
        or not np.isfinite(weight).all()
        or np.any(weight < 0)
        or weight.sum() <= 0
    ):
        raise ValueError("bad sample weights")
    center = np.average(x, axis=0, weights=weight)
    mean = np.average(y, axis=0, weights=weight)
    root = np.sqrt(weight)[:, None]
    a = (x - center) * root
    b = (y - mean) * root
    gram = a.T @ a
    gram.flat[:: len(gram) + 1] += 0.1
    w = np.linalg.solve(gram, a.T @ b)
    return w, mean - center @ w


def partitions(path=VECTORS, config=CONFIG):
    from scripts.refund_q8 import predict

    rows, x, meta = local_vectors(LOCAL_VECTORS, LOCAL_CONFIG)
    binary = read(BINARY)
    if binary["fit"] != read(FROZEN)["fit"] or any(
        abs(predict(v, binary["head"]) - item["raw"]) > 1e-6
        for v, item in zip(x, meta["records"], strict=True)
    ):
        raise ValueError("deployment mismatch")
    extra, values, info = vectors(path, config)
    sizes = meta["source"]["rows"] + info["source"]["rows"]
    examples = list(zip(rows + extra, x + values, meta["records"] + info["records"], strict=True))
    result = {}
    start = 0
    for name, n in zip(
        ("base", "base_dev", "contrast", "contrast_dev", "support", "support_dev"),
        sizes,
        strict=True,
    ):
        result[name] = examples[start : start + n]
        start += n
    if start != len(examples):
        raise ValueError("incomplete partitions")
    return result


def calibrate(obj, dev, include_support):
    """Balance corpora, not row counts. The zero-transfer control never calibrates on Bitext."""
    import numpy as np

    reader = Semantic(obj)
    temps = np.arange(3, 101, dtype=float) / 100
    losses, acc = {}, {}
    for name, samples in dev.items():
        targets = np.array([CLASSES.index(r.kind) for r, _, _ in samples])
        logits = np.array([reader.logits(v) for _, v, _ in samples])
        a = logits[None, :, :] / temps[:, None, None]
        a -= a.max(axis=2, keepdims=True)
        nll = np.log(np.exp(a).sum(axis=2)) - a[:, np.arange(len(targets)), targets]
        losses[name] = nll.mean(axis=1)
        acc[name] = int((logits.argmax(axis=1) == targets).sum())
    use = [z for name, z in losses.items() if include_support or name != "support_dev"]
    idx = int(np.mean(use, axis=0).argmin())
    obj["temperature"] = float(temps[idx])
    return dict(
        temperature=obj["temperature"],
        correct=acc,
        nll={k: round(float(v[idx]), 8) for k, v in losses.items()},
        mean_nll=round(float(np.mean([v[idx] for v in losses.values()])), 8),
    )


def fit(path=VECTORS, config=CONFIG):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"
    import numpy as np

    parts = partitions(path, config)
    dev = {k: v for k, v in parts.items() if k.endswith("_dev")}
    train = parts["base"] + parts["contrast"]
    support = parts["support"]
    samples = train + support
    x = np.asarray([v for _, v, _ in samples], dtype=np.float64)
    targets = np.eye(len(CLASSES))[[CLASSES.index(r.kind) for r, _, _ in samples]]
    candidates = []
    models = []
    for weight in GRID:
        sample_weight = np.r_[np.ones(len(train)), np.full(len(support), weight)]
        w, bias = weighted(x, targets, sample_weight)
        obj = dict(
            classes=list(CLASSES),
            weight=weight,
            temperature=1.0,
            heads=[
                dict(w=base64.b64encode(PACK.pack(*col)).decode("ascii"), b=round(float(b), 10))
                for col, b in zip(w.T, bias, strict=True)
            ],
        )
        scores = calibrate(obj, dev, weight > 0)
        models.append(obj)
        candidates.append(dict(weight=weight, **scores))
    best = min(range(1, len(GRID)), key=lambda i: (candidates[i]["mean_nll"], GRID[i]))
    return dict(
        schema="llmguard.shift.transfer.v2",
        deployment=sha(FROZEN),
        binary=sha(BINARY),
        local=sha(LOCAL_VECTORS),
        vectors=sha(path),
        sizes={k: len(v) for k, v in parts.items()},
        candidates=candidates,
        selection=dict(rule="lowest_mean_dev_nll_nonzero", weight=GRID[best]),
        models=dict(augmented=models[0], transfer=models[best]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("prepare", "collect", "fit", "check"))
    p.add_argument("--vectors", type=Path, default=VECTORS)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--partial", type=Path, default=PARTIAL)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--heads", type=Path, default=MODEL)
    args = p.parse_args()
    if args.action == "collect":
        collect(args)
    elif args.action == "prepare":
        print(prepare(args.raw, args.source))
    else:
        obj = fit(args.vectors, args.config)
        if args.action == "fit":
            save(args.heads, obj)
        elif obj != read(args.heads):
            raise ValueError("changed fit")
        print(obj["selection"])


if __name__ == "__main__":
    main()
