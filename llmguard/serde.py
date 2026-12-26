"""Strict JSON and bounded local files shared by the CLI and replay format."""

import json
import math
from pathlib import Path
from typing import Any


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def parse(text: str) -> Any:
    try:
        data = json.loads(
            text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite
        )
        if "\\u" in text:
            json.dumps(data, ensure_ascii=False).encode()
        return data
    except (ValueError, RecursionError, OverflowError) as e:
        raise ValueError("invalid JSON") from e


def read(path: Path, limit: int = 4 * 1024 * 1024) -> str:
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("input too large")
    return data.decode("utf-8-sig")


def dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def write(path: Path, text: str) -> None:
    """Avoid truncating an input, previous run, or symlink target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
