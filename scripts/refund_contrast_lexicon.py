"""Transfer a few lexical roles from the pinned Qwen input table. No training at runtime."""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

from scripts.qwen_base import BASE, FILES, sha
from scripts.refund_contrast_source import FOLDER
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import unpack

ROLES = FOLDER / "roles.txt"
TABLE = FOLDER / "roles.json.gz"
LABELS = ("action", "fault", "other", "glue")


def inputs():
    lines = ROLES.read_text(encoding="utf8").splitlines()[1:]
    data = {k: terms.split() for k, terms in (x.split("|") for x in lines)}
    words = [w for items in data.values() for w in items]
    require(tuple(data) == LABELS and len(set(words)) == len(words), "ambiguous term")
    return data


def project(base=BASE):
    """One unit vector per written word. Never open raw weights in the runtime host."""
    limit_threads()
    check_memory()
    import numpy as np
    from tokenizers import Tokenizer

    info = {k: sha(base / k) for k in ("model.safetensors", "tokenizer.json")}
    require(all(FILES[k][1] == h for k, h in info.items()), "unexpected Qwen weights")
    path = base / "model.safetensors"
    with path.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        obj = json.loads(f.read(length))["embed_tokens.weight"]
        require(
            obj == dict(dtype="BF16", shape=[151669, 1024], data_offsets=[0, 310618112]),
            "input table",
        )
    arr = np.memmap(path, dtype="<u2", mode="r", offset=8 + length, shape=(151669, 1024))
    enc = Tokenizer.from_file(str(base / "tokenizer.json"))

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

    def embeds(ids):
        x = arr[ids].astype("<u4")
        x <<= 16
        return unit(x.view("<f4").astype(np.float64))

    # Use the usual leading-space form for English. Avoid a partial byte token.
    vocab = {}
    for i in range(enc.get_vocab_size(with_added_tokens=False)):
        w = enc.decode([i])
        if re.fullmatch("[一-鿿]{1,4}", w):
            vocab[w] = i
        elif re.fullmatch(" [a-z]{2,20}", w):
            vocab[w[1:]] = i

    def rep(w):
        if w in vocab:
            return embeds([vocab[w]])[0]
        s = (" " if w.isascii() else "") + w
        return unit(embeds(enc.encode(s, add_special_tokens=False).ids).mean(0))

    # Separate training for each script. Keep only the top category and a quantized
    # gap. The output contains no token IDs, tokenizer or embedding coordinates.
    table = {}
    training = {}
    for en in (False, True):
        pairs = [
            (w, j) for j, words in enumerate(inputs().values()) for w in words if w.isascii() == en
        ]
        training["en" if en else "zh"] = len(pairs)
        x = np.array([rep(w) for w, _ in pairs])
        y = np.eye(len(LABELS))[[j for _, j in pairs]]
        mu = x.mean(0)
        x -= mu
        weights = x.T @ np.linalg.solve(x @ x.T + 0.55 * np.eye(len(x)), y - y.mean(0))
        keys = [w for w in vocab if w.isascii() == en]
        for i in range(0, len(keys), 1024):
            batch = keys[i : i + 1024]
            scores = (embeds([vocab[w] for w in batch]) - mu) @ weights
            for w, s in zip(batch, scores, strict=True):
                j, k = s.argsort()[-2:]
                gap = int(round(100 * (s[k] - s[j])))
                if gap >= 4:
                    table[w] = 10 * gap + int(k)
    return dict(source=info, seeds=sha(ROLES), training=training, roles=list(LABELS), terms=table)


def lookup(path=TABLE):
    obj = unpack(path)
    table = obj["terms"]
    require(
        obj["seeds"] == sha(ROLES)
        and tuple(obj["roles"]) == LABELS
        and all(FILES[k][1] == v for k, v in obj["source"].items())
        and all(type(z) is int and 4 <= z // 10 and z % 10 < len(LABELS) for z in table.values()),
        "invalid lexical transfer",
    )
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--path", type=Path, default=TABLE)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    if a.fit:
        doc = project(a.base)
        if not a.path.exists():
            compress(a.path, doc)
        require(digest(doc) == digest(unpack(a.path)), "different role table")
    print(len(lookup(a.path)), sha(a.path))
