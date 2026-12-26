"""Collect bounded Q8 embeddings, then fit the in-domain and mixed-domain heads offline."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import struct
import time
from contextlib import contextmanager
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read, write
from scripts.refund_q8 import arguments, predict, runtime
from scripts.refund_shift_data import DATA, fingerprint, fitting, split_check

VECTORS = DATA / "refund-shift-train.bin.gz"
CONFIG = DATA / "refund-shift-vectors.json"
MODEL = DATA / "refund-shift-heads.json"
PACK = struct.Struct("<1024f")


@contextmanager
def encoder_for(cpu, base, server):
    ref = read(FROZEN)
    file = cpu / "fit.json"
    if sha(file) != ref["fit"] or sha(server) != ref["runtime"]["server"]:
        raise ValueError("unrecognized runtime or binary head")
    binary = read(file)["head"]
    with runtime(cpu, base, server, ref["build"]["gguf"]) as enc:
        if enc.stats["tokenizers"] != ref["runtime"]["tokenizers"]:
            raise ValueError("wrong tokenizer version")
        yield enc, binary


def source():
    train, dev = fitting("train"), fitting("dev")
    split_check([train, dev])
    return dict(
        train=fingerprint(train),
        dev=fingerprint(dev),
        reference=sha(FROZEN),
        rows=[len(train), len(dev)],
    ), train + dev


def collect(args):
    path = args.partial
    meta, rows = source()
    if args.vectors.exists() or args.config.exists():
        raise FileExistsError("choose fresh targets")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("x", encoding="ascii") as f:
            print(json.dumps(meta), file=f)
    lines = path.read_text(encoding="ascii").splitlines()
    if json.loads(lines[0]) != meta or len(lines) > len(rows) + 1:
        raise ValueError("different cached fitting data")
    data = bytearray()
    with (
        encoder_for(args.cpu, args.base, args.server) as (enc, head),
        path.open("a", encoding="ascii") as out,
    ):
        for i, row in enumerate(rows):
            ids = enc.tokens(row.text)
            if not ids:
                raise ValueError("input exceeds token limit")
            if i < len(lines) - 1:
                record = json.loads(lines[i + 1])
                binary = base64.b64decode(record["v"], validate=True)
                v = PACK.unpack(binary)
                if (
                    record["key"] != row.key
                    or record["n"] != len(ids)
                    or not abs(math.hypot(*v) - 1) < 1e-4
                    or abs(record["raw"] - predict(v, head)) > 1e-5
                ):
                    raise ValueError("invalid training cache")
            else:
                start = time.perf_counter()
                v = enc.embed(ids)
                binary = PACK.pack(*v)
                record = dict(
                    key=row.key,
                    n=len(ids),
                    ms=round(1000 * (time.perf_counter() - start), 3),
                    raw=predict(v, head),
                    v=base64.b64encode(binary).decode("ascii"),
                )
                print(json.dumps(record), file=out, flush=True)
            data.extend(binary)
            if i % 100 == 0:
                print("Vectors", i + 1, "free MiB", enc.stats["minimum_available_mib"], flush=True)
        stats = enc.stats
    with (
        args.vectors.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as buf,
    ):
        buf.write(data)
    details = [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()[1:]]
    write(
        args.config,
        dict(
            source=meta,
            sha256=sha(args.vectors),
            runtime=stats,
            records=[{k: v for k, v in row.items() if k != "v"} for row in details],
        ),
    )
    print("Saved", len(rows), stats)


def vectors(path, config):
    meta, rows = source()
    header = read(config)
    if (
        header["source"] != meta
        or sha(path) != header["sha256"]
        or header["runtime"]["threads"] != 2
    ):
        raise ValueError("changed vector inventory")
    with gzip.open(path, "rb") as f:
        data = f.read((len(rows) + 1) * PACK.size)
    values = list(PACK.iter_unpack(data))
    for v, r, item in zip(values, rows, header["records"], strict=True):
        if (
            not abs(math.hypot(*v) - 1) < 1e-4
            or r.key != item["key"]
            or not 1 <= item["n"] <= 128
            or not math.isfinite(item["raw"])
            or not item["ms"] > 0
        ):
            raise ValueError("invalid collected vector or record")
    return rows, values, header


def distribution(logits, temp):
    if (
        not 0.01 <= temp <= 10
        or len(logits) not in (3, 4)
        or not all(math.isfinite(x) for x in logits)
    ):
        raise ValueError("bad temperature or logits")
    peak = max(logits)
    vals = [math.exp((x - peak) / temp) for x in logits]
    return [round(x / math.fsum(vals), 8) for x in vals]


class Semantic:
    """Operates only on a normalized embedding shared with the frozen Q8 scorer."""

    def __init__(self, model):
        self.heads = [
            dict(w=PACK.unpack(base64.b64decode(h["w"], validate=True)), b=h["b"])
            for h in model["heads"]
        ]
        self.temp = model["temperature"]

    def logits(self, v):
        return [round(predict(v, h), 7) for h in self.heads]

    def classify(self, v):
        return distribution(self.logits(v), self.temp)


def fit(path=VECTORS, config=CONFIG):
    import os

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    import numpy as np

    from scripts.refund_shift_data import CLASSES
    from scripts.refund_student import ridge

    rows, values, meta = vectors(path, config)
    x = np.asarray(values, dtype=np.float64)
    y = np.array([CLASSES.index(r.kind) for r in rows])
    first = meta["source"]["rows"][0]
    result = {}
    for tag, count in [("local", 3), ("open", 4)]:
        train = [i for i in range(first) if y[i] < count]
        dev = [i for i in range(first, len(rows)) if y[i] < count]
        weights, bias = ridge(x[train], np.eye(count)[y[train]])
        obj = dict(
            classes=list(CLASSES[:count]),
            train=len(train),
            dev=len(dev),
            temperature=1.0,
            heads=[
                dict(w=base64.b64encode(PACK.pack(*w)).decode("ascii"), b=round(float(b), 10))
                for w, b in zip(weights.T, bias, strict=True)
            ],
        )
        fn = Semantic(obj)
        examples = [(fn.logits(values[i]), y[i]) for i in dev]

        def loss(t, examples=examples):
            return -math.fsum(
                math.log(max(distribution(z, t)[k], 1e-8)) for z, k in examples
            ) / len(examples)

        grid = [n / 100 for n in range(3, 101)] + [1.5, 2.0]
        temp = min(grid, key=lambda t: (loss(t), -t))
        obj.update(temperature=temp, nll=round(loss(temp), 8), uncalibrated=round(loss(1), 8))
        result[tag] = obj
    return dict(
        schema="llmguard.shift.heads.v1", source=meta["source"], vectors=sha(path), models=result
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("collect", "fit"))
    p.add_argument("--vectors", type=Path, default=VECTORS)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--partial", type=Path, default=Path("reports/iteration02/fit.jsonl"))
    p.add_argument("--output", type=Path, default=MODEL)
    args = p.parse_args()
    if args.action == "collect":
        collect(args)
    else:
        write(args.output, fit(args.vectors, args.config))


if __name__ == "__main__":
    main()
