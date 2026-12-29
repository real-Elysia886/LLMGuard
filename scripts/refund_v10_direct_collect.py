"""Collect the four possible short replies per scene without selecting on an earlier decision."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_clarify_collect import ROOT, check, digest, load, save
from scripts.refund_gguf import limit_threads
from scripts.refund_v9_samples import LABELS, SEEDS
from scripts.refund_v9_train import OUT
from scripts.refund_v10_collect import V9, tokenizer
from scripts.refund_v10_data import masked, order
from scripts.refund_v10_demo import models_checked
from scripts.refund_v10_live import PHASES, measure, resident, verify_call

DIRECT = ROOT / "evidence/amount-v10-direct"
MODELS = ("base", "task", *(f"s{i}" for i in SEEDS), "general7")


def prompts(phase):
    rows = {c.key + "-" + k: masked(c.messages[k]) for c, k in order(phase) if k in LABELS}
    check(len(set(rows.values())) == len(rows) == 144, "four possible replies")
    return rows


def binding(lock, heads, report):
    return digest(
        [
            sha(ROOT / "docs/refund-v10-direct-plan.md"),
            sha(Path(__file__)),
            digest(lock),
            digest(heads),
            digest(report),
            MODELS,
            list(prompts("first").items()),
        ]
    )


def validate(doc, study, model, phase, lock, heads):
    check(phase in PHASES and model in MODELS, "unknown condition")
    identity = digest([study, model, phase])
    check(doc["id"] == identity, "wrong study or condition")
    texts = prompts(phase)
    check(list(doc["rows"]) == list(texts), "reply order")
    for key, text in texts.items():
        row = doc["rows"][key]
        obs = row["observation"]
        ids = lock["ids"][key]
        check(row["binding"] == digest([identity, key, ids, obs]), "reply binding")
        verify_call(obs, model, text, heads[1].get(model), ids)


def collect(folder, models):
    limit_threads()
    lock, heads, report = models_checked()
    study = binding(lock, heads, report)
    tok = tokenizer()
    spec = load(V9 / "lock.json.gz")["spec"]
    for phase in PHASES:
        texts = prompts(phase)
        check(all(tok.encode(t).ids == lock["ids"][k] for k, t in texts.items()), "tokenization")
        for name in MODELS if phase == "first" else reversed(MODELS):
            dest = folder / f"{name}-{phase}.json.gz"
            if dest.exists():
                validate(load(dest), study, name, phase, lock, heads)
                print("checked existing", dest.name, flush=True)
                continue
            identity = digest([study, name, phase])
            rows = {}
            with resident([name], spec, models) as (services, _, _):
                for i, (k, text) in enumerate(texts.items(), 1):
                    obs = measure(services[name], name, tok, text, False, heads[1].get(name))
                    rows[k] = dict(
                        observation=obs, binding=digest([identity, k, lock["ids"][k], obs])
                    )
                    if i % 36 == 0:
                        print(phase, name, i, flush=True)
            doc = dict(id=identity, rows=rows)
            validate(doc, study, name, phase, lock, heads)
            check(binding(lock, heads, report) == study, "source changed")
            save(dest, doc)
            print("saved", dest.name, digest(doc), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="new capture directory")
    parser.add_argument("--models", type=Path, default=OUT)
    args = parser.parse_args()
    collect(args.folder, args.models)
