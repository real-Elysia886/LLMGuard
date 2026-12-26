"""Read-only research preview. This module cannot approve, issue or persist a refund."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmguard.utterance import candidate, mask, normalize
from scripts.qwen_base import BASE, sha
from scripts.refund_eval import install, read
from scripts.refund_review import EDITED, LOCK
from scripts.refund_student import score


def predict(model, ids, head):
    import numpy as np
    import torch

    with torch.no_grad():
        vector = model.finish(*model.prefix([ids]))[0].double().cpu().numpy()
        return float(vector @ np.asarray(head["w"]) + head["b"])


def preview(message, student, guard, encode):
    draft = candidate(message)
    if draft.reason != "check_intent":
        keep = draft.proposal is not None and draft.proposal.tool == "refund"
        return dict(keep=keep, path="host", calls=0, tokens=0, reason=draft.reason)
    text = mask(normalize(message))
    margin = score(student, text)
    if margin < guard["student"]:
        return dict(keep=False, path="student", calls=0, tokens=0, student=margin)
    if encode is None:
        return dict(keep=False, path="needs_review", calls=0, tokens=0, student=margin)
    value, n = encode(text)
    if not n:
        return dict(keep=False, path="too_long", calls=0, tokens=0, student=margin)
    return dict(
        keep=value >= guard["teacher"],
        path="lora",
        calls=1,
        tokens=n,
        student=margin,
        teacher=value,
    )


def callback(model, head):
    def encode(text):
        ids = model.tokens(text)
        return (predict(model, ids, head), len(ids)) if ids else (None, 0)

    return encode


def run(message, directory, lock, base, use_gpu):
    params = read(lock)["runs"]["edited"]
    training = params["training"]
    path = directory / "heads.json"
    if training["heads"] != sha(path):
        raise ValueError("mismatched classifier")
    heads = read(path)

    def lazy(text):
        from scripts.refund_encoder import Budget, Encoder

        path = directory / "adapter.safetensors"
        if training["adapter"] != sha(path):
            raise ValueError("mismatched adapter")
        model = Encoder(base, Budget())
        install(model, path)
        model.check()
        return callback(model, heads["lora"])(text)

    return preview(message, heads["distilled"], params["screen"], lazy if use_gpu else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message")
    parser.add_argument("--run", type=Path, default=EDITED)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument(
        "--gpu", action="store_true", help="allow local Qwen3 review only if selected"
    )
    args = parser.parse_args()
    result = run(args.message, args.run, args.lock, args.base, args.gpu)
    print(json.dumps({"preview_only": True, **result}))
