"""Two-thread, loopback-only Q8 review. Fit on train and calibrate on dev only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from llmguard.runtime import inference
from scripts.qwen_base import BASE, FILES, REVISION, sha
from scripts.refund_data import rows, training
from scripts.refund_eval import read, write
from scripts.refund_gguf import CPU, MODEL, check_memory, limit_threads
from scripts.refund_review import EDITED, LOCK, screen
from scripts.refund_student import ridge, score
from scripts.utterance_features import fingerprint

SERVER = Path("reports/local-model/runtime/llama-server.exe")
LIMIT = 128
DIM = 1024


def vector(provider, ids):
    if not 1 <= len(ids) <= LIMIT or ids[-1] != 151643:
        raise ValueError("expected a complete Qwen3 sequence with terminal pooling token")
    v, n = provider.embed(ids)
    if (
        n != len(ids)
        or type(v) is not list
        or len(v) != DIM
        or not all(type(x) in (int, float) and math.isfinite(x) for x in v)
        or abs(math.hypot(*v) - 1) > 1e-4
    ):
        raise ValueError("invalid Q8 response or changed token count")
    return v


class Encoder:
    def __init__(self, provider, tokenizer, stats):
        self.provider = provider
        self.tokenizer = tokenizer
        self.stats = stats

    def tokens(self, text):
        ids = self.tokenizer.encode(text).ids
        return ids if len(ids) <= LIMIT else []

    def embed(self, ids):
        import psutil

        self.stats["minimum_available_mib"] = min(
            self.stats["minimum_available_mib"], check_memory()
        )
        v = vector(self.provider, ids)
        proc = psutil.Process()
        for tag, processes in (("client", [proc]), ("server", proc.children())):
            for process in processes:
                info = process.memory_info()
                key = tag + "_peak_mib"
                self.stats[key] = max(
                    self.stats.get(key, 0), getattr(info, "peak_wset", info.rss) // 1024**2
                )
        return v

    def predict(self, text, head):
        ids = self.tokens(text)
        if not ids:
            return None, 0
        return predict(self.embed(ids), head), len(ids)


def predict(v, head):
    y = math.fsum(a * b for a, b in zip(v, head["w"], strict=True)) + head["b"]
    if not math.isfinite(y):
        raise ValueError("invalid Q8 score")
    return y


@contextmanager
def runtime(directory, base, server, expected):
    start = time.perf_counter()
    limit_threads()
    from tokenizers import Tokenizer

    tok = base / "tokenizer.json"
    if sha(tok) != FILES[tok.name][1] or sha(directory / MODEL) != expected:
        raise ValueError("unexpected tokenizer or model")
    tokenizer = Tokenizer.from_file(str(tok))
    if tokenizer.truncation is not None:
        raise ValueError("truncation must be disabled")
    stats = dict(
        threads=2,
        minimum_available_mib=check_memory(),
        server=sha(server),
        tokenizers=version("tokenizers"),
        psutil=version("psutil"),
    )
    with inference(server, directory / MODEL, threads=2, pooling="last") as provider:
        stats["ready_ms"] = round(1000 * (time.perf_counter() - start), 3)
        yield Encoder(provider, tokenizer, stats)


def fit(directory, base, server, run, lock):
    target = directory / "fit.json"
    if target.exists():
        raise FileExistsError("choose a new deployment directory")
    edited = read(lock)["runs"]["edited"]
    report = edited["training"]
    build = read(directory / "build.json")
    if (
        build["base"] != REVISION
        or build["adapter"] != report["adapter"]
        or build["merged_projections"] != 8
        or sha(run / "heads.json") != report["heads"]
        or report.get("augmentation") != "matched_edits"
    ):
        raise ValueError("unexpected build or training run")
    student = read(run / "heads.json")["distilled"]
    texts, labels = training(True)
    corpus = fingerprint(texts, labels, len(texts))
    if corpus != report["train_sha256"]:
        raise ValueError("changed training corpus")
    dev = [r for r in rows("dev") if r.route()[0] != "host"]
    start = time.perf_counter()
    with runtime(directory, base, server, build["gguf"]) as encoder:
        import numpy as np

        # Bound the cost of resuming after a low-memory stop. No held-out vectors.
        identity = json.dumps(
            [
                build["gguf"],
                corpus,
                encoder.stats["server"],
                encoder.stats["tokenizers"],
                [r.text for r in dev],
            ]
        )
        cache = directory / ("fit-" + hashlib.sha256(identity.encode()).hexdigest()[:16])
        cache.mkdir(exist_ok=True)
        data = texts + [r.text for r in dev]
        matrix = np.empty((len(data), DIM))
        for i, text in enumerate(data):
            path = cache / f"{i}.npy"
            if not path.exists():
                v = encoder.embed(encoder.tokens(text))
                with path.with_suffix(".tmp").open("wb") as stream:
                    np.save(stream, v, allow_pickle=False)
                path.with_suffix(".tmp").replace(path)
            row = np.load(path, allow_pickle=False)
            if row.shape != (DIM,) or not abs(np.linalg.norm(row) - 1) < 1e-4:
                raise ValueError("bad cache")
            matrix[i] = row
            if (i + 1) % 100 == 0:
                print(
                    i + 1,
                    len(data),
                    round(time.perf_counter() - start, 1),
                    encoder.stats["minimum_available_mib"],
                    flush=True,
                )
        check_memory()
        w, b = ridge(matrix[: len(texts)], np.asarray(labels, dtype=float))
        head = dict(w=w.tolist(), b=float(b))
        cal = {
            r.key: dict(lora=predict(v, head), distilled=score(student, r.text))
            for r, v in zip(dev, matrix[len(texts) :], strict=True)
        }
        guard = screen(cal)
        if guard["student"] != edited["screen"]["student"] or any(
            value["distilled"] != edited["calibration"][k]["distilled"] for k, value in cal.items()
        ):
            raise ValueError("student changed")
        write(
            target,
            dict(
                build=build,
                train_sha256=corpus,
                train=len(texts),
                dev=len(dev),
                calibration=cal,
                screen=guard,
                student=student,
                head=head,
                train_s=round(time.perf_counter() - start, 2),
                numpy=version("numpy"),
                runtime=encoder.stats,
            ),
        )
        print(guard, encoder.stats)


def arguments(p):
    p.add_argument("--cpu", type=Path, default=CPU)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--server", type=Path, default=SERVER)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--run", type=Path, default=EDITED)
    p.add_argument("--lock", type=Path, default=LOCK)
    args = p.parse_args()
    fit(args.cpu, args.base, args.server, args.run, args.lock)
