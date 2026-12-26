"""One normalized Qwen hidden state and a quantized linear classifier.

The only possible outcomes are keeping an existing candidate or deferring it.
A score is a signed regression margin, never a probability or a grant.
"""

from __future__ import annotations

import base64
import math
import re
import struct
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from typing import Any

from llmguard.providers import LLMProvider, ProviderError
from llmguard.serde import parse

DIM = 896
WEIGHT_ID = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
MODEL = "qwen2.5-0.5b-instruct-q4_k_m"
_VECTOR = struct.Struct(f"<{DIM}h")
_HEAD = struct.Struct(f"<{DIM}b")


def encode(vector: list[float]) -> str:
    """Round before scoring, so replay uses exactly the same features as live inference."""
    if (
        type(vector) is not list
        or len(vector) != DIM
        or not all(type(v) in (int, float) and -1 <= v <= 1 for v in vector)
        or not 0.999 <= sum(x * x for x in vector) <= 1.001
    ):
        raise ValueError("expected one unit-length 896-dimensional vector")
    return base64.b64encode(_VECTOR.pack(*(round(32767 * x) for x in vector))).decode("ascii")


def _read_bytes(text: str, length: int) -> bytes:
    if type(text) is not str or len(text) != 4 * ((length + 2) // 3):
        raise ValueError("invalid feature length")
    raw = base64.b64decode(text, validate=True)
    if len(raw) != length or base64.b64encode(raw).decode("ascii") != text:
        raise ValueError("invalid feature encoding")
    return raw


def decode(text: str) -> tuple[float, ...]:
    values = _VECTOR.unpack(_read_bytes(text, _VECTOR.size))
    result = tuple(v / 32767 for v in values)
    if min(values) < -32767 or not 0.998 <= sum(x * x for x in result) <= 1.002:
        raise ValueError("invalid hidden state")
    return result


def quantize(weights: list[float]) -> tuple[str, float]:
    scale = max(map(abs, weights)) / 127
    if not scale or len(weights) != DIM:
        raise ValueError("invalid probe weights")
    raw = _HEAD.pack(*(round(v / scale) for v in weights))
    return base64.b64encode(raw).decode("ascii"), round(scale, 10)


def vector_score(vector: tuple[float, ...], params: dict[str, Any]) -> float:
    weights = _HEAD.unpack(_read_bytes(params["weights"], DIM))
    dot = sum(x * w for x, w in zip(vector, weights, strict=True))
    return round(float(dot * params["scale"] + params["bias"]), 6)


def ngrams(text: str) -> dict[str, float]:
    """A cheap lexical control using exactly the same training fragments."""
    s = "^" + " ".join(text.casefold().split()) + "$"
    counts = Counter(s[i : i + n] for n in (1, 2, 3) for i in range(len(s) - n + 1))
    length = math.sqrt(sum(v * v for v in counts.values()))
    return {k: v / length for k, v in counts.items()}


def lexical_score(text: str, params: dict[str, Any]) -> float:
    w = params["terms"]
    value = sum(x * w.get(k, 0.0) for k, x in ngrams(text).items())
    return round(float(value + params["bias"]), 6)


@lru_cache(maxsize=1)
def head() -> dict[str, Any]:
    data = parse(
        files("llmguard").joinpath("assets").joinpath("probe.json").read_text(encoding="utf-8")
    )
    if (
        data["schema"] != "llmguard.probe.v1"
        or data["weights_sha256"] != WEIGHT_ID
        or data["pooling"] not in ("mean", "last")
    ):
        raise ValueError("unexpected probe")
    return dict(data)


# A description of damage can be embedded in a hypothetical situation. Its
# positive nouns alone cannot establish that the event actually happened.
_CONDITIONAL = re.compile(
    r"倘若|设想|设定|之时|情况下|待.{1,16}(?:同意|签收|核实|完成|通过)|万一|等到|"
    r"\b(?:suppos(?:e|ing)|imagin(?:e|ing)|assum(?:e|ing)|provided|unless|hypothetical|pending|once|whenever|until|scenario|conditional)\b",
    re.I,
)
SENTENCES = ("intent-student", "intent-linear", "intent-hybrid", "intent-host", "intent-pass")
ISOLATED = ("intent-selective", "intent-offline", "intent-vector")
SCOPED = ("intent-adaptive", "intent-local", "intent-eager", *ISOLATED)
ENCODERS = (
    "intent-probe",
    "intent-cascade",
    "intent-adaptive",
    "intent-eager",
    "intent-selective",
    "intent-vector",
    "intent-linear",
    "intent-hybrid",
)
OFFLINE_HEADS = (
    "intent-chars",
    "intent-light",
    "intent-local",
    "intent-offline",
    "intent-student",
    "intent-host",
    "intent-pass",
)
READOUTS = (*ENCODERS, *OFFLINE_HEADS)
GATED = ("intent-light", "intent-cascade", *SCOPED, *SENTENCES)
LIVE_PLANNERS = (
    "student",
    "hybrid",
    "linear",
    "focus",
    "selective",
    "offline",
    "vector",
    "local",
    "adaptive",
    "eager",
    "light",
    "probe",
    "cascade",
)


class Readout:
    """Per-message feature measurement, kept in memory only by the workbench."""

    def __init__(self, mode: str = "intent-probe"):
        if mode not in READOUTS:
            raise ValueError("unknown classifier")
        self.mode = mode
        self.band: float = head()["band"]
        self.fragment: str | None = None
        self.route = "unused"
        self.lexical: float | None = None
        self.feature: str | None = None
        self.score: float | None = None
        self.threshold: float = head()["lexical" if mode in OFFLINE_HEADS else "linear"][
            "threshold"
        ]

    def accept(self, fragment: str, provider: LLMProvider | None) -> bool:
        if self.route != "unused":
            raise ValueError("classifier already used")
        if self.mode in GATED and _CONDITIONAL.search(fragment):
            self.route = "conditional"
            return False
        if self.mode in GATED and self.mode not in ("intent-eager", "intent-vector"):
            self.lexical = lexical_score(fragment, head()["lexical"])
            residual = self.lexical - head()["lexical"]["threshold"]
            if abs(residual) >= head()["band"]:
                self.route = "lexical"
                self.score = self.lexical
                self.threshold = head()["lexical"]["threshold"]
                return residual >= 0
            if self.mode in OFFLINE_HEADS:
                self.route = "uncertain"
                return False
        if self.mode == "intent-chars":
            self.route = "lexical"
            self.score = lexical_score(fragment, head()["lexical"])
        else:
            self.route = "embedding"
            if provider is None:
                raise ProviderError("missing local model")
            vector, _ = provider.embed(fragment + chr(10))
            try:
                self.feature = encode(vector)
            except ValueError:
                raise ProviderError("invalid embedding") from None
            self.score = vector_score(decode(self.feature), head()["linear"])
        return self.score >= self.threshold


def get_readout(mode: str) -> Readout:
    """One instance per message, never reused across tickets or experiments."""
    if mode in SENTENCES:
        from llmguard.utterance import SentenceGate

        return SentenceGate(mode)
    return Readout(mode)
