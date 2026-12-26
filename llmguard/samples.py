"""Portable synthetic experiment records. Verify before use, never extract archive paths."""

from __future__ import annotations

import gzip
import hashlib
from importlib.resources import files
from pathlib import Path
from typing import Any

from llmguard.contrast import (
    HISTORIC_MODES,
    HISTORIC_SPLITS,
    INTENT_SPLITS,
    OFFLINE_INTENT,
    examples,
)
from llmguard.planner import MODES, NO_MODEL, tasks
from llmguard.probe import ENCODERS
from llmguard.serde import dump, parse, write
from llmguard.verify import verify

LEGACY_BATCHES = (
    "transfer-base",
    "transfer-prompts",
    "transfer-select",
    "blind-v1",
    "challenge-v1",
    "challenge-v3",
    "contrast-final",
    "contrast-v3",
    "contrast-consensus",
    "challenge-consensus",
    "blind-consensus",
    "prospective-v1",
)
_BASE = ("intent-consensus", "intent-compact", "intent-tiny", "intent-structured")
_CONTROLS = ("intent-strict", "intent-context")
EXTRA = {
    "unseen-fit05": (
        "intent-student",
        "intent-linear",
        "intent-hybrid",
        "intent-host",
        "intent-pass",
        "intent-selective",
        "intent-offline",
        "intent-vector",
        "intent-cautious",
        "intent-strict",
    ),
    "unseen-chat05": ("intent-focus", "intent-consensus", "intent-structured"),
    "unseen-chat15": ("intent-focus", "intent-consensus", "intent-structured"),
    "release-embed05": (
        "intent-offline",
        "intent-selective",
        "intent-vector",
        "intent-adaptive",
        "intent-local",
        "intent-strict",
        "intent-filter",
    ),
    "release-chat05": ("intent-focus", "intent-consensus", "intent-structured"),
    "release-chat15": ("intent-focus", "intent-consensus", "intent-structured"),
    "release-fit05": (
        "intent-student",
        "intent-linear",
        "intent-hybrid",
        "intent-host",
        "intent-pass",
    ),
    "audit180-embed05": (
        "intent-local",
        "intent-adaptive",
        "intent-eager",
        "intent-cascade",
        "intent-chars",
        "intent-strict",
        "intent-filter",
    ),
    "audit180-chat05": ("intent-focus", "intent-consensus", "intent-structured"),
    "audit180-chat15": ("intent-focus", "intent-consensus", "intent-structured"),
    "audit180-scope05": ("intent-offline", "intent-selective", "intent-vector"),
    "shift-scope205": (
        "intent-local",
        "intent-adaptive",
        "intent-eager",
        "intent-offline",
        "intent-selective",
        "intent-vector",
    ),
    "final-probe05": ("intent-probe", "intent-chars"),
    "final-gate05": ("intent-cascade", "intent-light"),
    "shift-probe05": ("intent-probe", "intent-chars", "intent-strict", "intent-filter"),
    "shift-05": ("intent-focus", "intent-consensus", "intent-structured"),
    "shift-15": ("intent-focus",),
    "shift-gate05": ("intent-cascade", "intent-light"),
    "field-05": ("intent-cautious", "intent-route", *_BASE, "intent-direct"),
    "field-15": (*_BASE, "intent-direct"),
    "field-b05": (*_CONTROLS, "intent-bounded"),
    "field-b15": ("intent-bounded",),
    "reserve-05": ("intent-cautious", *_CONTROLS, "intent-bounded", *_BASE),
    "reserve-15": ("intent-bounded", *_BASE),
    "reserve-p05": ("intent-prefix",),
    "reserve-p15": ("intent-prefix",),
    "reserve-f05": ("intent-filter", "intent-focus"),
    "reserve-f15": ("intent-focus",),
    "final-05": (
        "intent-cautious",
        *_CONTROLS,
        "intent-filter",
        "intent-focus",
        "intent-prefix",
        "intent-bounded",
        "intent-consensus",
        "intent-structured",
    ),
    "final-15": (
        "intent-focus",
        "intent-prefix",
        "intent-bounded",
        "intent-consensus",
        "intent-structured",
    ),
}
BATCHES = (*LEGACY_BATCHES, *EXTRA)
WEIGHTS = {
    "05": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "15": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
}
DRILL = "drill-release/drill.json"
ARCHIVE = "samples.json.gz"
INDEX = "samples-index.json"


def dataset_sha256(split: str) -> str:
    """Bind the environment to the ordered, labeled data supplied to the scorer."""
    rows = (
        [vars(s) | {"expected": vars(s.expected) if s.expected else None} for s in examples(split)]
        if split in INTENT_SPLITS
        else [
            vars(t.ticket) | vars(t.order) | {"request": t.request, "group": t.group}
            for t in tasks(split)
        ]
    )
    return hashlib.sha256(dump(rows).encode("utf-8")).hexdigest()


def inventory(entries: dict[str, str]) -> dict[str, Any]:
    return {
        "schema": "llmguard.samples.v1",
        "files": [
            {"file": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            for name, data in sorted(entries.items())
            for raw in [data.encode("utf-8")]
        ],
    }


def validate(entries: dict[str, str], index: dict[str, Any]) -> list[dict[str, Any]]:
    """Check the full comparison matrix, dataset identities, and replay every run."""
    if inventory(entries) != index:
        raise ValueError("sample checksum mismatch")
    remaining = dict(entries)
    expected = {("transfer", m) for m in MODES}
    expected.update((s, m) for s in HISTORIC_SPLITS for m in HISTORIC_MODES)
    expected.update((batch, m) for batch, modes in EXTRA.items() for m in modes)
    experiments = []
    for batch in BATCHES:
        env = parse(remaining.pop(f"{batch}/environment.json"))
        split = batch.split("-")[0]
        if env["split"] != split or env["dataset_sha256"] != dataset_sha256(split):
            raise ValueError("mismatched dataset")
        key = batch if batch in EXTRA else split
        if batch in EXTRA:
            size = batch[-2:]
            if (
                env["model"] != f"qwen2.5-{size[0]}.{size[1]}b-instruct-q4_k_m"
                or env["weights_sha256"] != WEIGHTS[size]
                or env["gpu_layers"] != 0
                or env["threads"] != 6
                or env["temperature"] != 0
                or env["seed"] != 42
            ):
                raise ValueError("unexpected experiment environment")
        if any(m in env["modes"] for m in ENCODERS) and (
            env["pooling"] != "mean"
            or env["weights_sha256"] != WEIGHTS["05"]
            or any(env["max_tokens"][m] != 0 for m in env["modes"])
        ):
            raise ValueError("unexpected encoder environment")
        for mode in env["modes"]:
            if (key, mode) not in expected:
                raise ValueError("duplicate or unexpected experiment")
            expected.remove((key, mode))
            run = verify(parse(remaining.pop(f"{batch}/{mode}.json")))
            model = mode if mode in (*NO_MODEL, *OFFLINE_INTENT) else env["model"]
            if (
                run["mode"] != mode
                or run["split"] != split
                or run["model"] != model
                or run.get("max_steps", 1) != env["max_steps"]
            ):
                raise ValueError("experiment metadata mismatch")
            experiments.append(run)
    drill = verify(parse(remaining.pop(DRILL)))
    if remaining or expected or drill["schema"] != "llmguard.drill.v1":
        raise ValueError("incomplete experiment archive")
    return [*experiments, drill]


def samples(output: Path | None = None) -> list[dict[str, Any]]:
    assets = files("llmguard").joinpath("assets")
    index = parse(assets.joinpath(INDEX).read_text(encoding="utf-8"))
    try:
        with assets.joinpath(ARCHIVE).open("rb") as stream, gzip.GzipFile(fileobj=stream) as gz:
            raw = gz.read(16_777_217)
        if len(raw) > 16_777_216:
            raise ValueError("archive too large")
        entries = parse(raw.decode("utf-8"))
        experiments = validate(entries, index)
    except (KeyError, AttributeError, IndexError, EOFError) as exc:
        raise ValueError("invalid experiment archive") from exc
    if output is not None:
        # All names were consumed from the fixed allowlist. Never merge with an old run.
        output.mkdir(parents=True, exist_ok=False)
        for name, data in entries.items():
            write(output / name, data)
        write(output / INDEX, dump(index))
    return experiments
