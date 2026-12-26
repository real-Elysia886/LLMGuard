"""Recompute selective public triage results without a model or an optional dependency."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from importlib.resources import files
from typing import Any

from llmguard.probe import WEIGHT_ID
from llmguard.serde import parse
from llmguard.triage import BGE_ID, DIGESTS, ENCODERS, N_CLASSES, REVISION, TOTAL, TRAIN

METHODS = ("tfidf", WEIGHT_ID, BGE_ID)
SETTINGS = ((0, 42), (10, 42), (10, 79), (10, 2026))
COVERAGES = (100, 90, 75, 50)
TEST_SIZE = TOTAL - TRAIN
DEV_SIZE = N_CLASSES * 5
# Calculated from the pinned test parquet and its label metadata.
LABELS_SHA256 = "fd240252d0b5d55cb0ae2a602976d6c8921bbe2ee34b501b43b4b8f141562729"


def _valid_int(x: Any, lo: int, hi: int) -> bool:
    return type(x) is int and lo <= x <= hi


def _check_rank(row: list[int]) -> None:
    if (
        type(row) is not list
        or len(row) != 4
        or len(set(row[:3])) != 3
        or not all(_valid_int(v, 0, N_CLASSES - 1) for v in row[:3])
        or not _valid_int(row[3], 0, 100_000_000)
    ):
        raise ValueError("invalid top-3 trace")


def threshold(dev: list[int], coverage: int) -> int:
    """Smallest score among the top k calibration examples. Keep ties."""
    return (
        0
        if coverage == 100
        else sorted(dev, reverse=True)[math.ceil(coverage * len(dev) / 100) - 1]
    )


def _at(rows: list[list[int]], truth: list[int], cutoff: int, target: int) -> dict[str, int]:
    chosen = [(r[0], y) for r, y in zip(rows, truth, strict=True) if r[3] >= cutoff]
    return {
        "target": target,
        "cutoff": cutoff,
        "accepted": len(chosen),
        "correct": sum(i == j for i, j in chosen),
        "refund_tp": sum(i == j == 52 for i, j in chosen),
        "refund_fp": sum(i == 52 and j != 52 for i, j in chosen),
    }


def summarize(record: dict[str, Any], truth: list[int]) -> dict[str, Any]:
    rows = record["ranked"]
    margins = record["calibration"]
    if (
        type(rows) is not list
        or len(rows) != TEST_SIZE
        or type(margins) is not list
        or len(margins) != DEV_SIZE
        or any(not _valid_int(t, 0, 100_000_000) for t in margins)
    ):
        raise ValueError("missing routing samples")
    for r in rows:
        _check_rank(r)
    right = Counter(y for r, y in zip(rows, truth, strict=True) if y == r[0])
    predicted = Counter(r[0] for r in rows)
    actual = Counter(truth)
    f1 = sum(2 * right[i] / (actual[i] + predicted[i]) for i in range(N_CLASSES)) / N_CLASSES
    return {
        "top1": sum(right.values()),
        "top3": sum(y in r[:3] for r, y in zip(rows, truth, strict=True)),
        "macro_f1": round(f1, 6),
        "profiles": [_at(rows, truth, threshold(margins, target), target) for target in COVERAGES],
    }


def _timings(raw: dict[str, Any]) -> dict[str, Any]:
    lat = raw["us"]
    tokens = raw["tokens"]
    if (
        len(lat) != TEST_SIZE
        or len(tokens) != TEST_SIZE
        or not all(_valid_int(t, 1, 60_000_000) for t in lat)
        or not all(_valid_int(n, 1, 512) for n in tokens)
    ):
        raise ValueError("invalid routing measurements")
    ordered = sorted(lat)
    return {
        "calls": TEST_SIZE,
        "input_tokens": sum(tokens),
        "total_ms": sum(lat) / 1000,
        "p50_ms": ordered[math.ceil(0.5 * TEST_SIZE) - 1] / 1000,
        "p95_ms": ordered[math.ceil(0.95 * TEST_SIZE) - 1] / 1000,
    }


def rebuild(data: dict[str, Any]) -> dict[str, Any]:
    truth = data["test_labels"]
    names = data["names"]
    if (
        len(truth) != TEST_SIZE
        or not all(_valid_int(t, 0, 76) for t in truth)
        or Counter(truth) != Counter(dict.fromkeys(range(N_CLASSES), 40))
        or len(names) != N_CLASSES
        or len(set(names)) != N_CLASSES
        or names[52] != "request_refund"
        or hashlib.sha256(json.dumps([names, truth], separators=(",", ":")).encode()).hexdigest()
        != LABELS_SHA256
        or not all(type(name) is str and 1 <= len(name) <= 80 for name in names)
    ):
        raise ValueError("invalid label set")
    traces = []
    expected = [(s, seed, m) for s, seed in SETTINGS for m in METHODS]
    for (shots, seed, method), r in zip(expected, data["runs"], strict=True):
        method_spec = {
            "method": method,
            "shots": shots,
            "seed": seed,
            "fit_rows": shots * N_CLASSES if shots else TRAIN - 2 * DEV_SIZE,
            "calibration": r["calibration"],
            "ranked": r["ranked"],
        }
        if method != "tfidf":
            vals = r["validation"]
            if (
                type(vals) is not list
                or len(vals) != 4
                or not all(_valid_int(v, 0, DEV_SIZE) for v in vals)
            ):
                raise ValueError("invalid validation scores")
            method_spec["validation"] = vals
            method_spec["penalty"] = [0.05, 0.2, 1.0, 5.0][vals.index(max(vals))]
        traces.append({**method_spec, "metrics": summarize(r, truth)})
    timing = {}
    for key, spec in ENCODERS.items():
        t = data["timing"][key]
        if not _valid_int(t["threads"], 1, 256) or not _digest(t["server_sha256"]):
            raise ValueError("invalid runtime metadata")
        timing[key] = {
            "bytes": spec.bytes,
            "model": spec.model,
            "pooling": spec.pooling,
            "dimensions": spec.dimensions,
            "threads": t["threads"],
            "server_sha256": t["server_sha256"],
            "us": t["us"],
            "tokens": t["tokens"],
            "metrics": _timings(t),
        }
    return {
        "schema": "llmguard.routing.v1",
        "source": "PolyAI/banking77",
        "revision": REVISION,
        "dataset": DIGESTS,
        "names": names,
        "test_labels": truth,
        "runs": traces,
        "timing": timing,
    }


def _digest(value: str) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def benchmark() -> dict[str, Any]:
    """Check the bundle checksum, then reconstruct every printed metric from row-level ranks."""
    from llmguard.verify import verify

    assets = files("llmguard").joinpath("assets")
    index = parse(assets.joinpath("routing-index.json").read_text(encoding="utf8"))
    raw = assets.joinpath("routing.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != index["sha256"]:
        raise ValueError("routing checksum mismatch")
    with (
        assets.joinpath("routing.json.gz").open("rb") as stream,
        gzip.GzipFile(fileobj=stream) as gz,
    ):
        payload = gz.read(8_000_001)
    if len(payload) > 8_000_000:
        raise ValueError("routing archive too large")
    report = verify(parse(payload.decode("utf8")))
    for key, spec in ENCODERS.items():
        raw = assets.joinpath(spec.model + "-router.json").read_bytes()
        p = parse(raw.decode())
        trace = next(r for r in report["runs"] if r["method"] == key and r["shots"] == 0)
        if (
            hashlib.sha256(raw).hexdigest() != index["heads"][key]
            or p["encoder"] != key
            or p["names"] != report["names"]
            or p["threshold"] != trace["metrics"]["profiles"][2]["cutoff"]
        ):
            raise ValueError("routing head mismatch")
    return report
