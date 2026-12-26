"""Stream the pinned BF16 base and merge the edited adapter into a local Q8_0 GGUF."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path

from scripts.qwen_base import BASE, REVISION, sha, verify
from scripts.refund_eval import read, write
from scripts.refund_review import EDITED, LOCK

CPU = Path("reports/specialize/cpu")
MODEL = "refund-q8.gguf"


def limit_threads():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import psutil

    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    check_memory(1800)


def check_memory(required=1024):
    import psutil

    mb = psutil.virtual_memory().available // 1024**2
    if mb < required:
        raise RuntimeError(f"resource stop at {mb} MiB available")
    return mb


def metadata(writer, base):
    import gguf

    cfg = read(base / "config.json")
    writer.add_name("LLMGuard Qwen3 edited research encoder")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_block_count(cfg["num_hidden_layers"])
    writer.add_context_length(cfg["max_position_embeddings"])
    writer.add_embedding_length(cfg["hidden_size"])
    writer.add_feed_forward_length(cfg["intermediate_size"])
    writer.add_head_count(cfg["num_attention_heads"])
    writer.add_head_count_kv(cfg["num_key_value_heads"])
    writer.add_key_length(cfg["head_dim"])
    writer.add_value_length(cfg["head_dim"])
    writer.add_rope_dimension_count(cfg["head_dim"])
    writer.add_rope_freq_base(cfg["rope_theta"])
    writer.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    writer.add_causal_attention(True)
    writer.add_pooling_type(gguf.PoolingType.LAST)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    tokenizer = read(base / "tokenizer.json")
    vocab = [""] * cfg["vocab_size"]
    types = [gguf.TokenType.NORMAL] * len(vocab)
    for word, i in tokenizer["model"]["vocab"].items():
        vocab[i] = word
    for item in tokenizer["added_tokens"]:
        i = item["id"]
        vocab[i] = item["content"]
        types[i] = gguf.TokenType.CONTROL if item["special"] else gguf.TokenType.USER_DEFINED
    if not all(vocab):
        raise ValueError("incomplete tokenizer")
    writer.add_token_list(vocab)
    writer.add_token_types(types)
    writer.add_token_merges([" ".join(pair) for pair in tokenizer["model"]["merges"]])
    writer.add_bos_token_id(cfg["bos_token_id"])
    writer.add_eos_token_id(cfg["eos_token_id"])
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)


def merge(base, directory, lock, output):
    limit_threads()
    import gguf
    import numpy as np
    import psutil
    from safetensors.numpy import load_file

    start = time.perf_counter()
    verify(base)
    report = read(lock)["runs"]["edited"]["training"]
    adapter = directory / "adapter.safetensors"
    if report["revision"] != REVISION or sha(adapter) != report["adapter"] or report["rank"] != 4:
        raise ValueError("unexpected adapter")
    factors = load_file(adapter)
    mapping = {
        f"layers.{i}.self_attn.{tag}_proj.weight": f"l{i}_{tag}_proj"
        for i in range(24, 28)
        for tag in ("q", "v")
    }
    if set(factors) != {f"{name}.{m}" for name in mapping.values() for m in ("a", "b")}:
        raise ValueError("incorrect LoRA targets")
    path = output / MODEL
    output.mkdir(exist_ok=True, parents=True)
    if path.exists() or (output / "build.json").exists():
        raise FileExistsError("choose a new deployment directory")
    writer = gguf.GGUFWriter(path, "qwen3")
    metadata(writer, base)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 28)
    source = base / "model.safetensors"
    # This specific input has a pinned digest, little-endian BF16 and no other dtypes.
    with source.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        for k, spec in header.items():
            shape = spec["shape"]
            name = names.get_name("model." + k, try_suffixes=(".weight",))
            if not name or spec["dtype"] != "BF16" or len(shape) not in (1, 2):
                raise ValueError("unknown tensor")
            if len(shape) == 1:
                writer.add_tensor_info(name, shape, np.dtype("float32"), math.prod(shape) * 4)
            else:
                if shape[1] % 32:
                    raise ValueError("unsupported block size")
                writer.add_tensor_info(
                    name,
                    shape,
                    np.dtype("float32"),
                    math.prod(shape) // 32 * 34,
                    raw_dtype=gguf.GGMLQuantizationType.Q8_0,
                )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        lowest = check_memory()
        merged = 0
        try:
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                for k, spec in header.items():
                    shape = spec["shape"]
                    f.seek(8 + length + spec["data_offsets"][0])
                    if len(shape) == 1:
                        w = np.fromfile(f, dtype="<u2", count=shape[0])
                        writer.write_tensor_data((w.astype("<u4") << 16).view("<f4"))
                        continue
                    buf = np.memmap(
                        Path(tmp) / "buf",
                        mode="w+",
                        dtype=np.uint8,
                        shape=(shape[0], shape[1] // 32 * 34),
                    )
                    if k in mapping:
                        merged += 1
                    for i in range(0, shape[0], 512):
                        lowest = min(lowest, check_memory())
                        n = min(512, shape[0] - i)
                        raw = np.fromfile(f, dtype="<u2", count=n * shape[1])
                        w = (raw.astype("<u4") << 16).view("<f4").reshape(n, shape[1])
                        if k in mapping:
                            tag = mapping[k]
                            w += 2.0 * (factors[tag + ".b"][i : i + n] @ factors[tag + ".a"])
                        buf[i : i + n] = gguf.quantize(w, gguf.GGMLQuantizationType.Q8_0)
                    writer.write_tensor_data(buf)
                    del buf
        finally:
            writer.close()
    if merged != 8:
        raise ValueError("missing projection")
    result = {
        "base": REVISION,
        "adapter": report["adapter"],
        "gguf": sha(path),
        "size": path.stat().st_size,
        "merged_projections": merged,
        "elapsed_s": round(time.perf_counter() - start, 2),
        "minimum_available_mib": lowest,
        "peak_working_set_mib": getattr(psutil.Process().memory_info(), "peak_wset", 0) // 1024**2,
    }
    write(output / "build.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--run", type=Path, default=EDITED)
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--output", type=Path, default=CPU)
    args = p.parse_args()
    merge(args.base, args.run, args.lock, args.output)
