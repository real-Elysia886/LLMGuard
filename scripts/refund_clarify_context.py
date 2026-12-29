"""Ablate all but the last customer line. Fit on train, select on dev, score on hold."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from llmguard.runtime import inference
from scripts.qwen_base import BASE, sha
from scripts.refund_clarify import lexical
from scripts.refund_clarify_collect import (
    PATHS,
    ROOT,
    SERVER,
    check,
    digest,
    load,
    pack,
    save,
    unpack,
)
from scripts.refund_clarify_reply_collect import FOLDER, check_lock
from scripts.refund_clarify_reply_data import branches
from scripts.refund_clarify_reply_eval import LEARNED, choose, predict
from scripts.refund_clarify_reply_train import OUT
from scripts.refund_clarify_roles_eval import logit
from scripts.refund_gguf import MODEL
from scripts.refund_q8 import vector
from scripts.refund_student import ridge

DEST = ROOT / "evidence/clarify-context"
PLAN = ROOT / "docs/refund-clarify-context-plan.md"


def examples(part):
    rows = []
    for c in branches(part):
        if (dialogue := c.visible()) is not None:
            opening, question, last = dialogue.splitlines()
            check(opening.startswith("Customer: ") and question.startswith("Agent: "), "format")
            check(last.startswith("Customer: ") and last.count("[sum]") == 1, "suffix")
            rows.append((c, last))
    check(len(rows) == {"train": 144, "dev": 72, "hold": 216}[part], "wrong split")
    return rows


def unique_lines(rows):
    return list(dict.fromkeys(t for _, t in rows))


def capture(lock, lines, model, identity):
    from tokenizers import Tokenizer

    paths = {"base": PATHS["base"], "reply": model / "cpu" / MODEL}
    check(sha(SERVER) == lock["runtime"], "runtime")
    source = BASE / "tokenizer.json"
    check(sha(source) == lock["tokenizer"], "tokenizer")
    tokenizer = Tokenizer.from_file(str(source))
    result: dict[str, Any] = {}
    for arm, path in paths.items():
        check(sha(path) == lock["models"][arm], "weights")
        vectors = {}
        with inference(SERVER, path, threads=2, pooling="last") as service:
            for text in lines:
                ids = tokenizer.encode(text).ids
                output = pack(vector(service, ids))
                vectors[text] = dict(
                    ids=ids, out=output, binding=digest([identity, arm, text, ids, output])
                )
        result[arm] = vectors
    return result


def features(data, lines, identity):
    check(set(data) == {"base", "reply"}, "wrong encoders")
    values = {"words": {s: lexical(s) for s in lines}}
    for arm, vectors in data.items():
        check(list(vectors) == lines, "wrong rows")
        values[arm] = {}
        for text, row in vectors.items():
            ids = row["ids"]
            check(
                1 <= len(ids) <= 128
                and ids[-1] == 151643
                and all(type(i) is int and 0 <= i < 151669 for i in ids),
                "pooling",
            )
            check(row["binding"] == digest([identity, arm, text, ids, row["out"]]), "vector drift")
            values[arm][text] = unpack(row["out"])
    return values


def learn(train, dev, values, saved=None):
    check(all(c.group.startswith("train-") for c, _ in train) and len(train) == 144, "train only")
    models = {}
    for arm in LEARNED:
        if saved is None:
            import numpy as np

            w, b = ridge(
                np.asarray([values[arm][t] for _, t in train], dtype=np.float64),
                np.asarray([1 if c.positive else -1 for c, _ in train], dtype=np.float64),
            )
            head = dict(ask=w.tolist(), bias=float(b))
        else:
            head = saved[arm]["head"]
        selected, grid = choose([c for c, _ in dev], [logit(head, values[arm][t]) for _, t in dev])
        models[arm] = dict(head=head, selected=selected, grid=grid)
    return models


def compare(held, prior, values, models, full):
    lines = unique_lines(held)
    labels: dict[str, set[bool]] = {t: set() for t in lines}
    for c, t in held:
        labels[t].add(c.positive)
    result: dict[str, Any] = dict(
        held=len(held),
        distinct=len(lines),
        repeated=len(set(prior).intersection(lines)),
        mixed_labels=sum(len(x) > 1 for x in labels.values()),
        arms={},
    )
    for arm in LEARNED:
        original = [r for r in full["arms"][arm]["first"]["rows"] if r["candidate"]]
        rows = []
        for (c, text), r in zip(held, original, strict=True):
            check(c.key == r["key"] and c.positive == r["positive"], "different candidate")
            choice, score = predict(models[arm], values[arm][text])
            rows.append(
                dict(
                    key=c.key,
                    positive=c.positive,
                    last=choice,
                    score=score,
                    full=r["confirm"],
                    seen=text in prior,
                )
            )

        def metrics(subset):
            return {
                key: dict(
                    correct=sum(r[key] == r["positive"] for r in subset),
                    right=sum(r[key] and r["positive"] for r in subset),
                    false=sum(r[key] and not r["positive"] for r in subset),
                )
                for key in ("full", "last")
            }

        unseen = [r for r in rows if not r["seen"]]
        result["arms"][arm] = dict(
            **metrics(rows),
            changed=sum(r["last"] != r["full"] for r in rows),
            unseen=dict(n=len(unseen), **metrics(unseen)),
            rows=rows,
        )
    return result


def run(folder: Path, mode: str, model: Path = OUT):
    lock = load(FOLDER / "lock.json.gz")
    check_lock(lock)
    protocol = dict(lock=digest(lock), code=sha(Path(__file__)), plan=sha(PLAN))
    train, dev = examples("train"), examples("dev")
    lines = unique_lines(train) + unique_lines(dev)
    check(len(lines) == len(set(lines)), "shared development suffix")
    fit = folder / "fit.json.gz"
    if mode == "fit":
        check(not fit.exists(), "choose fresh folder")
        data = capture(lock, lines, model, digest(protocol))
        models = learn(train, dev, features(data, lines, digest(protocol)))
        save(fit, dict(protocol=protocol, data=data, models=models))
        print({k: m["selected"] for k, m in models.items()})
        return

    fitted = load(fit)
    check(protocol == fitted["protocol"], "study drift")
    values = features(fitted["data"], lines, digest(protocol))
    models = fitted["models"]
    recalibrated = learn(train, dev, values, models)
    check(digest(models) == digest(recalibrated), "calibration drift")
    if mode == "refit":
        import numpy as np

        for arm, new in learn(train, dev, values).items():
            old = models[arm]
            check(old["grid"] == new["grid"] and old["selected"] == new["selected"], "dev drift")
            for name in ("ask", "bias"):
                check(
                    np.allclose(old["head"][name], new["head"][name], rtol=1e-9, atol=1e-10),
                    "fit drift",
                )
        print("Verified last-line refit")
        return

    held = examples("hold")
    report = folder / "report.json.gz"
    full = load(FOLDER / "report.json.gz")
    check(full["lock"] == protocol["lock"], "unrelated parent")
    identity = digest([digest(fitted), digest(full)])
    texts = unique_lines(held)
    if mode == "report":
        check(not report.exists(), "choose fresh folder")
        data = capture(lock, texts, model, identity)
    else:
        data = load(report)["data"]
    result = compare(held, lines, features(data, texts, identity), models, full)
    document = dict(identity=identity, data=data, result=result)
    if mode == "report":
        save(report, document)
    check(digest(document) == digest(load(report)), "report drift")
    for arm, stats in result["arms"].items():
        print(arm, {k: v for k, v in stats.items() if k != "rows"})
    print("Verified", digest(document))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", default="verify", choices=("fit", "refit", "report", "verify")
    )
    parser.add_argument("--folder", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.folder, args.mode, args.model)
