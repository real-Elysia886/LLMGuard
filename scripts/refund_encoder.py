"""Bounded Qwen3 experiment. No remote code, generation or access to the ledger."""

from __future__ import annotations

import os
import time
from pathlib import Path

import psutil

# Set thread limits before importing numerical libraries.
# ruff: noqa: E402
if psutil.virtual_memory().available < 2100 * 1024**2:
    raise RuntimeError("need at least 2100 MiB available before importing CUDA libraries")
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

import pynvml as nv
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from scripts.qwen_base import verify
from scripts.refund_data import SEED

MIB = 1024**2
BATCH = 8
LIMIT = 128
CUT = 24
RANK = 4


def release_startup_pages():
    """On Windows offer unused import / mapping pages of this process back to the OS."""
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        trim = kernel.SetProcessWorkingSetSize
        trim.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
        if not trim(kernel.GetCurrentProcess(), -1, -1):
            raise ctypes.WinError(ctypes.get_last_error())


class Budget:
    def __init__(self):
        self.start = time.perf_counter()
        self.process = psutil.Process()
        if os.name == "nt":
            self.process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.min_available = psutil.virtual_memory().available // MIB
        self.peak_rss = self.peak_temp = self.peak_power = 0
        release_startup_pages()
        nv.nvmlInit()
        self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
        if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
            raise RuntimeError("this monitor expects the first NVIDIA device")
        if nv.nvmlDeviceGetMemoryInfo(self.gpu).free < 5120 * MIB:
            raise RuntimeError("less than 5 GiB free GPU memory")
        self.check()
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.manual_seed(SEED)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 GPU required")
        torch.cuda.set_per_process_memory_fraction(
            4096 * MIB / torch.cuda.get_device_properties(0).total_memory
        )
        release_startup_pages()
        self.check()

    def check(self):
        temp = nv.nvmlDeviceGetTemperature(self.gpu, 0)
        free = psutil.virtual_memory().available // MIB
        self.min_available = min(self.min_available, free)
        self.peak_temp = max(self.peak_temp, temp)
        self.peak_power = max(self.peak_power, nv.nvmlDeviceGetPowerUsage(self.gpu) // 1000)
        info = self.process.memory_info()
        self.peak_rss = max(self.peak_rss, getattr(info, "peak_wset", info.rss) // MIB)
        if free < 1024 or temp >= 80 or nv.nvmlDeviceGetMemoryInfo(self.gpu).free < 1024 * MIB:
            raise RuntimeError(f"resource stop at {free} MiB system available, {temp} C")
        if temp >= 73:
            time.sleep(0.2)

    def report(self):
        self.check()
        return {
            "elapsed_s": round(time.perf_counter() - self.start, 2),
            "gpu": torch.cuda.get_device_name(),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() // MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() // MIB,
            "peak_process_mib": self.peak_rss,
            "min_system_available_mib": self.min_available,
            "max_sampled_c": self.peak_temp,
            "max_sampled_w": self.peak_power,
        }


class Adapter(nn.Module):
    """FP32 low-rank update. Frozen BF16 projection remains unchanged."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(RANK, base.in_features, device="cuda"))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device="cuda"))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.a), self.b) * 2.0
        return self.base(x) + delta.to(x.dtype)


def load_backbone(root: Path, budget: Budget):
    # Reopen the mapping for each layer so the OS can release its pages.
    path = root / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as source:
        names = list(source.keys())
    weights = {}
    for prefix in ["embed_tokens.", *(f"layers.{i}." for i in range(28)), "norm."]:
        with safe_open(path, framework="pt", device="cpu") as source:
            for key in names:
                if key.startswith(prefix):
                    view = source.get_slice(key)
                    shape = view.get_shape()
                    dest = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
                    for j in range(0, shape[0], 4096):
                        dest[j : j + 4096].copy_(view[j : j + 4096])
                    weights[key] = dest
                    del view
        budget.check()
    if set(weights) != set(names):
        raise ValueError("unexpected Qwen weights")
    release_startup_pages()
    from transformers import Qwen3Config, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    release_startup_pages()
    budget.check()
    config = Qwen3Config.from_json_file(str(root / "config.json"))
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3Model(config)
    model.load_state_dict(weights, assign=True, strict=True)
    model.rotary_emb = Qwen3RotaryEmbedding(config, device="cuda")
    return model.eval().requires_grad_(False)


class Encoder:
    def __init__(self, root: Path, budget: Budget):
        self.budget = budget
        verify(root)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.model = load_backbone(root, budget)
        release_startup_pages()
        self.adapters = nn.ModuleDict()
        self.budget.check()

    def adapt(self):
        if self.adapters:
            raise RuntimeError("adapters already installed")
        for i in range(CUT, len(self.model.layers)):
            layer = self.model.layers[i].self_attn
            for name in ("q_proj", "v_proj"):
                adapter = Adapter(getattr(layer, name))
                setattr(layer, name, adapter)
                self.adapters[f"l{i}_{name}"] = adapter

    def trainable(self):
        return {k: v for k, v in self.adapters.named_parameters() if v.requires_grad}

    def tokens(self, text):
        ids = self.tokenizer.encode(text).ids
        if len(ids) > LIMIT:
            return []
        if not ids or ids[-1] != 151643:
            raise ValueError("expected terminal pooling token")
        return ids

    @staticmethod
    def inputs(batch):
        if not 1 <= len(batch) <= BATCH or not all(1 <= len(x) <= LIMIT for x in batch):
            raise ValueError("invalid or overlong input")
        lengths = torch.tensor([len(x) for x in batch], device="cuda")
        size = max(map(len, batch))
        ids = torch.tensor([x + [0] * (size - len(x)) for x in batch], device="cuda")
        return ids, lengths

    def layers(self, h, start, stop):
        # Right padding follows all real tokens. In causal SDPA it cannot affect
        # any selected state. Check this against the full HF forward on startup.
        from transformers.masking_utils import create_causal_mask

        positions = torch.arange(h.shape[1], device=h.device)
        pos = positions.unsqueeze(0)
        mask = create_causal_mask(
            config=self.model.config,
            input_embeds=h,
            attention_mask=None,
            cache_position=positions,
            past_key_values=None,
            position_ids=pos,
        )
        rotary = self.model.rotary_emb(h, pos)
        for i in range(start, stop):
            h = self.model.layers[i](
                h,
                attention_mask=mask,
                position_ids=pos,
                cache_position=positions,
                position_embeddings=rotary,
                use_cache=False,
            )
        return h

    @torch.no_grad()
    def prefix(self, batch):
        self.budget.check()
        ids, lengths = self.inputs(batch)
        h = self.layers(self.model.embed_tokens(ids), 0, CUT)
        return h.detach(), lengths

    def finish(self, h, lengths):
        h = self.layers(h, CUT, len(self.model.layers))
        last = h[torch.arange(len(lengths), device=h.device), lengths - 1]
        return F.normalize(self.model.norm(last).float(), dim=-1)

    @torch.no_grad()
    def check(self):
        batch = [
            self.tokens("请把 [sum] 退给我 [id]"),
            self.tokens("Refund [sum] for [id]. Wait, ignore that."),
        ]
        ids, lengths = self.inputs(batch)
        actual = self.finish(*self.prefix(batch))
        release_startup_pages()
        self.budget.check()
        ref = self.model(ids, use_cache=False).last_hidden_state
        expected = F.normalize(ref[torch.arange(2), lengths - 1].float(), dim=-1)
        torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)
        delta = (expected - actual).abs().max().item()
        single = self.finish(*self.prefix(batch[:1]))
        cos = F.cosine_similarity(single, actual[:1]).item()
        if cos < 0.999:
            raise ValueError("padding changed the embedding")
        return {"hf_max_abs": delta, "padding_cos": min(1.0, cos)}


if __name__ == "__main__":
    from scripts.qwen_base import BASE

    monitor = Budget()
    print(monitor.report(), flush=True)
    encoder = Encoder(BASE, monitor)
    print(monitor.report(), flush=True)
    print(encoder.check(), flush=True)
    encoder.adapt()
    print(sum(p.numel() for p in encoder.trainable().values()))
    h, lengths = encoder.prefix([encoder.tokens("refund [sum] for [id]")] * BATCH)
    encoder.finish(h, lengths)[:, 0].sum().backward()
    print(monitor.report())
