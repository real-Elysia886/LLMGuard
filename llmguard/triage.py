"""Read-only English support triage. A queue suggestion cannot authorize a tool."""

from __future__ import annotations

import base64
import hashlib
import math
import struct
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from operator import mul
from typing import Any

from llmguard.probe import DIM, MODEL, WEIGHT_ID
from llmguard.providers import LLMProvider, ProviderError
from llmguard.serde import parse

BGE_ID = "ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514"
BGE = "bge-small-en-v1.5-q8_0"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
DIGESTS = {
    "train": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
    "test": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
}
N_CLASSES = 77
TRAIN = 10003
TOTAL = 13083


@dataclass(frozen=True)
class Encoder:
    model: str
    dimensions: int
    pooling: str
    bytes: int


ENCODERS = {
    WEIGHT_ID: Encoder(MODEL, DIM, "mean", 491400032),
    BGE_ID: Encoder(BGE, 384, "cls", 36806944),
}


def normalized(raw: list[float], dim: int) -> tuple[float, ...]:
    if (
        type(raw) is not list
        or len(raw) != dim
        or not all(type(v) in (int, float) and -1 <= v <= 1 for v in raw)
        or not 0.999 <= sum(v * v for v in raw) <= 1.001
    ):
        raise ValueError("unexpected feature")
    return tuple(round(32767 * x) / 32767 for x in raw)


def _scores_order(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)


@dataclass(frozen=True)
class Router:
    encoder: str
    names: tuple[str, ...]
    center: tuple[float, ...]
    weights: tuple[tuple[int, ...], ...]
    scales: tuple[float, ...]
    threshold: int

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> Router:
        spec = ENCODERS[params["encoder"]]
        dim = spec.dimensions
        data = base64.b64decode(params["weights"], validate=True)
        names = tuple(params["names"])
        center = tuple(params["center"])
        scales = tuple(params["scales"])
        threshold = params["threshold"]
        if (
            params["schema"] != "llmguard.router.v1"
            or params["dataset"] != DIGESTS
            or len(set(names)) != N_CLASSES
            or len(names) != N_CLASSES
            or len(center) != dim
            or len(scales) != N_CLASSES
            or len(data) != N_CLASSES * dim
            or not all(type(v) in (int, float) and math.isfinite(v) for v in (*scales, *center))
            or any(v <= 0 for v in scales)
            or type(threshold) is not int
            or threshold < 0
        ):
            raise ValueError("invalid routing head")
        rows = tuple(struct.iter_unpack(f"<{dim}b", data))
        return cls(params["encoder"], names, center, rows, scales, threshold)

    def scores(self, x: tuple[float, ...]) -> list[float]:
        centered = [a - b for a, b in zip(x, self.center, strict=True)]
        norm = math.sqrt(sum(t * t for t in centered))
        if not 1e-8 < norm <= 2.01:
            raise ValueError("invalid embedding norm")
        return [
            sum(map(mul, centered, row)) * scale / norm
            for row, scale in zip(self.weights, self.scales, strict=True)
        ]

    def classify(self, message: str, provider: LLMProvider) -> dict[str, Any]:
        """No grant, amount or order context is accepted here."""
        if type(message) is not str or not message.strip() or len(message.encode()) > 1024:
            raise ValueError("expected a short English question")
        start = time.perf_counter()
        spec = ENCODERS[self.encoder]
        try:
            raw, tokens = provider.embed(message + chr(10))
            if type(tokens) is not int or not 1 <= tokens <= 512:
                raise ValueError("invalid feature length")
            scores = self.scores(normalized(raw, spec.dimensions))
        except (ValueError, ProviderError):
            return {"status": "handoff", "reason": "encoder_error", "queue": None, "candidates": []}
        ranked = _scores_order(scores)
        margin = round((scores[ranked[0]] - scores[ranked[1]]) * 1_000_000)
        accept = margin >= self.threshold
        return {
            "status": "suggest" if accept else "handoff",
            "reason": "sufficient_margin" if accept else "low_margin",
            "model": spec.model,
            "queue": self.names[ranked[0]] if accept else None,
            "candidates": [self.names[i] for i in ranked[:3]],
            "margin": margin / 1_000_000,
            "threshold": self.threshold / 1_000_000,
            "tokens": tokens,
            "generated": 0,
            "elapsed_ms": round(1000 * (time.perf_counter() - start), 3),
        }


@lru_cache(maxsize=2)
def router(encoder: str = BGE_ID) -> Router:
    spec = ENCODERS[encoder]
    assets = files("llmguard").joinpath("assets")
    raw = assets.joinpath(spec.model + "-router.json").read_bytes()
    index = parse(assets.joinpath("routing-index.json").read_text(encoding="utf8"))
    if hashlib.sha256(raw).hexdigest() != index["heads"][encoder]:
        raise ValueError("router checksum mismatch")
    params = parse(raw.decode("utf8"))
    if params["encoder"] != encoder:
        raise ValueError("mismatched classifier")
    return Router.from_params(params)
