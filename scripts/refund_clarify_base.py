"""Reconstruct the unadapted Qwen3 Q8 control. Local files only, no adapter or training."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha, verify
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_gguf import CPU, MODEL, limit_threads

CONTROL = Path("reports/clarify/base-q8.gguf")


def build(target: Path) -> None:
    """Reuse the pinned GGUF layout. Recompute *every* tensor from the BF16 base."""
    limit_threads()
    import gguf
    import numpy as np

    verify(BASE)
    template = CPU / MODEL
    if sha(template) != read(FROZEN)["build"]["gguf"]:
        raise ValueError("wrong GGUF layout")
    source = gguf.GGUFReader(str(template))
    tensors = {t.name: t for t in source.tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 28)
    changed = set()
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    partial = target.with_suffix(".partial")
    with (BASE / "model.safetensors").open("rb") as f, partial.open("xb") as dst:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        start = min(t.data_offset for t in source.tensors)
        with template.open("rb") as src:
            metadata = src.read(start)
        tag = b"LLMGuard Qwen3 edited research encoder"
        if metadata.count(tag) != 1:
            raise ValueError("unexpected GGUF metadata")
        dst.write(metadata.replace(tag, tag.replace(b"edited", b"native")))
        for key, spec in header.items():
            name = names.get_name("model." + key, try_suffixes=(".weight",))
            t = tensors.pop(name)
            dims = spec["shape"]
            if spec["dtype"] != "BF16" or dims != list(reversed(t.shape)):
                raise ValueError(key)
            f.seek(8 + size + spec["data_offsets"][0])
            dst.seek(t.data_offset)
            original = t.data.view(np.uint8).reshape(-1)
            offset = 0
            for i in range(0, dims[0], 512):
                shape = (min(512, dims[0] - i), *dims[1:])
                raw = np.fromfile(f, dtype="<u2", count=math.prod(shape))
                w = (raw.astype("<u4") << 16).view("<f4").reshape(shape)
                if len(shape) == 2:
                    w = gguf.quantize(w, gguf.GGMLQuantizationType.Q8_0)
                data = w.view(np.uint8).reshape(-1)
                if not np.array_equal(original[offset : offset + data.size], data):
                    changed.add(name)
                dst.write(data.tobytes())
                offset += data.size
            if offset != t.n_bytes:
                raise ValueError(name)
    expected = {f"blk.{i}.attn_{p}.weight" for i in range(24, 28) for p in ("q", "v")}
    if tensors or changed != expected or partial.stat().st_size != template.stat().st_size:
        raise ValueError("unexpected control difference")
    partial.rename(target)
    print(
        json.dumps(
            dict(
                base=REVISION,
                gguf=sha(target),
                tensors=len(header),
                parameters=sum(math.prod(x["shape"]) for x in header.values()),
                changed=sorted(changed),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CONTROL)
    build(parser.parse_args().output)
