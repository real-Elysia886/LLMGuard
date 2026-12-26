"""Fetch only pinned non-executable tokenizer/config files and safetensors, with resume."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import requests

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
BASE = Path("reports/specialize/base")
FILES = {
    "config.json": (727, "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9"),
    "tokenizer_config.json": (
        9706,
        "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    ),
    "tokenizer.json": (
        11423705,
        "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    ),
    "model.safetensors": (
        1191586416,
        "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    ),
}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch(root: Path, name: str, size: int) -> None:
    part = root / (name + ".part")
    start = part.stat().st_size if part.exists() else 0
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true"
    while start < size:
        end = min(start + 16 * 1024**2, size) - 1
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
                with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise ValueError("unexpected range")
                    elif start or end + 1 != size:
                        raise ValueError("server does not support chunked download")
                    with part.open("ab") as dst:
                        for block in response.iter_content(256 * 1024):
                            if start + len(block) > end + 1:
                                raise ValueError("unexpected size")
                            dst.write(block)
                            start += len(block)
                    if start != end + 1:
                        raise requests.ConnectionError("short response")
                break
            except requests.RequestException as err:
                print(f"{name}: {type(err).__name__}, retry {attempt + 1}", flush=True)
                if attempt == 4:
                    raise RuntimeError("download interrupted, rerun to resume") from None
                time.sleep(2**attempt)
        print(f"{name} {start}/{size}", flush=True)
    if sha(part) != FILES[name][1]:
        raise ValueError(f"bad digest for {name}.part")
    part.rename(root / name)


def verify(root: Path, download: bool = False) -> None:
    if download:
        root.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        path = root / name
        if not path.exists() and download:
            fetch(root, name, size)
        if not path.is_file() or path.stat().st_size != size or sha(path) != digest:
            raise ValueError(f"missing or mismatched {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    verify(args.base, args.download)
    print(f"Verified {MODEL} at {REVISION}")
