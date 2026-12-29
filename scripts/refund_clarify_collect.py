"""Lock the study before data collection. Two independent cold starts per model on holdout."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import platform
import struct
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llmguard.guard import Order, Ticket
from llmguard.live import handle_request
from llmguard.providers import ProviderError, SingleCall
from llmguard.runtime import inference
from llmguard.serde import parse
from llmguard.session import Ledger
from scripts.qwen_base import BASE, FILES, sha
from scripts.refund_clarify import FORMAT, MODELS, SYSTEM, decide
from scripts.refund_clarify_base import CONTROL
from scripts.refund_clarify_data import Case
from scripts.refund_clarify_train import TASK, inputs
from scripts.refund_clarify_transfer import cases, original
from scripts.refund_data import training
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_gguf import CPU, MODEL, limit_threads
from scripts.refund_q8 import SERVER, vector
from scripts.utterance_features import fingerprint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/clarify-v2"
GENERAL = Path("reports/local-model/qwen2.5-1.5b-instruct-q4_k_m.gguf")
PATHS = {"base": CONTROL, "adapted": CPU / MODEL, "general": GENERAL, "task": TASK / "cpu" / MODEL}
SPLITS = ("train", "dev", "hold")
SOURCES = [
    "scripts/refund_clarify_train.py",
    "scripts/refund_encoder.py",
    "scripts/refund_train.py",
    "docs/refund-clarify-v2-plan.md",
    "scripts/refund_clarify_transfer.py",
    "scripts/refund_clarify_eval.py",
    "scripts/utterance_features.py",
    "scripts/refund_data.py",
    "scripts/refund_gguf.py",
    "scripts/qwen_base.py",
    "llmguard/audit.py",
    "scripts/refund_clarify.py",
    "scripts/refund_clarify_base.py",
    "scripts/refund_clarify_data.py",
    "scripts/refund_clarify_collect.py",
    "scripts/refund_student.py",
    "scripts/refund_q8.py",
    "llmguard/live.py",
    "llmguard/session.py",
    "llmguard/scope.py",
    "llmguard/clarification.py",
    "llmguard/agent.py",
    "llmguard/selection.py",
    "llmguard/utterance.py",
    "llmguard/ledger.py",
    "llmguard/guard.py",
    "llmguard/providers.py",
    "llmguard/runtime.py",
    "llmguard/dialogue.py",
    "llmguard/assets/utterance.json",
    "llmguard/serde.py",
    "llmguard/clause.py",
    "llmguard/focus.py",
    "llmguard/bounded.py",
    "llmguard/compact.py",
    "llmguard/probe.py",
    "llmguard/intake.py",
]


def digest(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def save(path: Path, obj: Any) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0))


def load(path: Path) -> Any:
    with gzip.open(path) as f:
        data = f.read(64 * 1024**2 + 1)
    if len(data) > 64 * 1024**2:
        raise ValueError("oversized evidence")
    return parse(data.decode())


def check(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def eligibility(c: Case) -> bool:
    seen = []

    def observe(text: str) -> str:
        seen.append(text)
        return decide(text, 0)

    with Ledger() as db:
        db.register(Ticket("MAIN", c.order, c.cents), Order(c.order, 10000))
        handle_request(db, "MAIN", c.text, clarifier=observe)
        check(db.counts()[1] == 0 and seen in ([], [c.visible()]), c.key)
    return bool(seen)


def inventory() -> dict[str, Any]:
    from llmguard.utterance import mask, normalize
    from scripts.utterance_features import corpus

    earlier = {mask(normalize(x)).casefold() for x in training(True)[0] + corpus()[0]}
    records = {}
    inputs: set[str] = {c.visible().casefold() for c in original("hold")}
    for part in SPLITS:
        texts = set()
        for c in cases(part):
            visible = c.visible()
            uid = visible.casefold()
            check(c.key not in records and uid not in inputs and uid not in earlier, c.key)
            check(c.order not in visible and str(c.cents // 100) not in visible, "mask")
            if c.family != "control":
                check(uid not in texts, "duplicate before host")
            texts.add(uid)
            records[c.key] = dict(
                raw=digest(asdict(c)),
                visible=digest(visible),
                group=c.group,
                eligible=eligibility(c),
            )
        inputs.update(texts)
    return records


def sources() -> dict[str, str]:
    return {k: sha(ROOT / k) for k in SOURCES}


def freeze(folder: Path) -> None:
    from tokenizers import Tokenizer

    tok = BASE / "tokenizer.json"
    check(sha(tok) == FILES[tok.name][1], "tokenizer")
    tokenizer = Tokenizer.from_file(str(tok))
    check(tokenizer.truncation is tokenizer.padding is None, "truncation")
    weights = {k: sha(v) for k, v in PATHS.items()}
    check(weights["adapted"] == read(FROZEN)["build"]["gguf"], "LoRA")
    records = inventory()
    for part in SPLITS:
        for c in cases(part):
            ids = tokenizer.encode(c.visible()).ids
            check(ids[-1] == 151643 and 1 <= len(ids) <= 128, "pooling")
            records[c.key]["tokens"] = ids
    lock = dict(
        schema="llmguard.clarify.v2",
        task_training=read(TASK / "training.json"),
        task_export=read(TASK / "cpu/build.json"),
        files=sources(),
        models=weights,
        tokens=sha(tok),
        runtime=sha(SERVER),
        records=records,
    )
    save(folder / "lock.json.gz", lock)
    print(digest(lock), len(records), weights)


def verified(folder: Path) -> dict[str, Any]:
    lock = load(folder / "lock.json.gz")
    check(lock["schema"] == "llmguard.clarify.v2" and lock["files"] == sources(), "sources")
    original_lock = load(ROOT / "evidence/clarify/lock.json.gz")
    check(
        digest(original_lock) == "60a98ded27156b441b02205f4af972c9a43fe92b319f2761f0d1544ff6c05d57"
        and lock["models"] == {**original_lock["models"], "task": lock["task_export"]["gguf"]}
        and lock["runtime"] == original_lock["runtime"],
        "control models changed",
    )
    train = lock["task_training"]
    texts, labels = inputs()
    check(
        train["train_sha256"] == fingerprint(texts, labels, len(texts))
        and train["train"] == len(texts)
        and train["train_positive"] == labels.count(1)
        and train["adapter"] == lock["task_export"]["adapter"]
        and train["revision"] == lock["task_export"]["base"]
        and train["trainable"] == 81920
        and train["rank"] == 4
        and train["first_layer"] == 24
        and train["epochs"] == len(train["loss"]) == 4
        and lock["task_export"]["merged_projections"] == 8
        and len(set(lock["models"].values())) == 4,
        "task training",
    )
    check(
        lock["models"]["adapted"] == read(ROOT / FROZEN)["build"]["gguf"]
        and lock["tokens"] == FILES["tokenizer.json"][1],
        "model binding",
    )
    inv = inventory()
    check(list(inv) == list(lock["records"]), "row order")
    for k, v in inv.items():
        tokens = lock["records"][k]["tokens"]
        check(
            lock["records"][k] == dict(v, tokens=tokens)
            and 1 <= len(tokens) <= 128
            and tokens[-1] == 151643
            and all(type(i) is int and 0 <= i < 151669 for i in tokens),
            k,
        )
    return dict(lock)


def pack(v: list[float]) -> str:
    import base64

    return base64.b64encode(struct.pack("<1024f", *v)).decode()


def unpack(s: str) -> list[float]:
    import base64

    raw = base64.b64decode(s, validate=True)
    check(len(raw) == 4096, "dimension")
    v = list(struct.unpack("<1024f", raw))
    check(abs(math.hypot(*v) - 1) < 1e-4 and pack(v) == s, "invalid vector")
    return v


def binding(lock: dict[str, Any], arm: str, c: Case, row: dict[str, Any]) -> str:
    return digest(
        [
            lock["models"][arm],
            lock["runtime"],
            lock["tokens"],
            c.key,
            lock["records"][c.key],
            {k: v for k, v in row.items() if k not in ("ms", "binding")},
        ]
    )


@contextmanager
def serve(arm: str, lock: dict[str, Any]):
    weights = PATHS[arm]
    check(sha(weights) == lock["models"][arm] and sha(SERVER) == lock["runtime"], "backend drift")
    start = time.perf_counter()
    with inference(
        SERVER, weights, threads=2, pooling=None if arm == "general" else "last"
    ) as model:
        ready = round(1000 * (time.perf_counter() - start), 3)

        def call(text, ids):
            t = time.perf_counter()
            out: dict[str, Any] = {}
            if arm == "general":
                meter = SingleCall(model)
                try:
                    answer = meter.generate(text, system=SYSTEM, max_tokens=6, schema=FORMAT)
                    choice = parse(answer)
                    check(type(choice) is int and 0 <= choice <= 4, "invalid digit")
                    out["out"] = choice
                except (ProviderError, ValueError):
                    out["out"] = None
                out["usage"] = meter.usage
            else:
                out["out"] = pack(vector(model, ids))
                out["usage"] = [len(ids), 0]
            out["ms"] = round((time.perf_counter() - t) * 1000, 4)
            return out

        warmup = call("hello", [9707, 151643])
        check(warmup["out"] is not None, "warmup error")
        yield ready, call


def collect(folder: Path, stage: str, arm: str) -> None:
    import psutil
    from tokenizers import Tokenizer

    limit_threads()
    lock = verified(folder)
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    check(sha(BASE / "tokenizer.json") == lock["tokens"], "tokenizer drift")
    check(stage != "fit" or arm != "general", "zero shot baseline")
    path = folder / f"{arm}-{stage}.json.gz"
    if path.exists():
        raise FileExistsError(path)
    identity = digest(lock)
    heads = None
    if stage != "fit":
        heads = load(folder / "heads.json.gz")
        check(heads["lock"] == identity, "freeze heads before holdout")
    items = cases("train") + cases("dev") if stage == "fit" else cases("hold")
    items = [c for c in items if stage == "fit" or lock["records"][c.key]["eligible"]]
    if stage == "repeat":
        items.reverse()
    records = {}
    client = psutil.Process()
    before = set(client.children())
    peak = 0
    with serve(arm, lock) as (ready, call):
        servers = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        check(len(servers) == 1, "cannot attribute model memory")
        for i, c in enumerate(items, 1):
            ids = lock["records"][c.key]["tokens"]
            check(tokenizer.encode(c.visible()).ids == ids, c.key)
            row = call(c.visible(), ids)
            mem = servers[0].memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            row["binding"] = binding(lock, arm, c, row)
            records[c.key] = row
            if i % 60 == 0:
                print(arm, stage, i, len(records), flush=True)
    check(sources() == lock["files"], "changed during collection")
    doc = dict(
        lock=identity,
        heads=digest(heads),
        arm=arm,
        stage=stage,
        ready_ms=ready,
        server_peak_bytes=peak,
        threads=2,
        system=[
            sys.version.split()[0],
            platform.system(),
            platform.machine(),
            platform.processor(),
        ],
        records=records,
    )
    save(path, doc)
    print(arm, stage, len(records), digest(doc), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "fit", "first", "repeat"))
    p.add_argument("--arm", choices=(*MODELS, "task"))
    p.add_argument("--folder", type=Path, default=DATA)
    cfg = p.parse_args()
    if cfg.stage == "freeze":
        freeze(cfg.folder)
    elif cfg.arm is None:
        p.error("--arm is required for inference")
    else:
        collect(cfg.folder, cfg.stage, cfg.arm)
