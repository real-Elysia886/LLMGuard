"""Record on-policy calls only. A complete run may also be checked with the base installation."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path
from typing import Any

from scripts.qwen_base import BASE, sha
from scripts.refund_clarify_chain_collect import models
from scripts.refund_clarify_collect import ROOT, SERVER, check, digest, load, pack, save, unpack
from scripts.refund_clarify_eval import number
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_gguf import limit_threads
from scripts.refund_q8 import vector
from scripts.refund_student import ridge
from scripts.refund_v9_collect import FOLDER as V9
from scripts.refund_v9_collect import calibration_rows, verify
from scripts.refund_v9_eval import calibrate
from scripts.refund_v9_samples import LABELS, samples
from scripts.refund_v9_train import OUT
from scripts.refund_v10_data import masked, order, scenes, validate
from scripts.refund_v10_live import PHASES, ROUTES, elapsed, measure, resident, ticket, verify_call

FOLDER = ROOT / "evidence/amount-v10"
FILES = (
    "docs/refund-v10-plan.md",
    "llmguard/amount_intake.py",
    "scripts/refund_v10_live.py",
    "scripts/refund_v10_collect.py",
    "scripts/refund_v10_data.py",
    "scripts/refund_v10_eval.py",
    "scripts/refund_clarify_eval.py",
    "llmguard/verify.py",
    "llmguard/guard.py",
    "llmguard/audit.py",
    "llmguard/agent.py",
    "llmguard/selection.py",
    "llmguard/dialogue.py",
    "llmguard/providers.py",
)


def inventory():
    lock = load(V9 / "lock.json.gz")
    verify(lock)
    heads = load(V9 / "heads.json.gz")
    prior = load(V9 / "report.json.gz")
    check(prior["heads"] == digest(heads) and prior["lock"] == digest(lock), "previous study")
    return dict(
        parent=digest(lock),
        heads=digest(heads),
        training=digest(calibration_rows()),
        cases=validate(),
        files={f: sha(ROOT / f) for f in FILES},
        routes=ROUTES,
        sequence=[c.key + "-" + k for c, k in order("first")],
        threads=2,
    )


def inputs():
    return {
        c.key + "-" + k: masked(c.messages[k])
        for c in scenes()
        for k in ("request", "background", *LABELS)
    }


def tokenizer():
    from tokenizers import Tokenizer

    spec = load(V9 / "lock.json.gz")["spec"]
    check(
        sha(SERVER) == spec["runtime"] and sha(BASE / "tokenizer.json") == spec["tokenizer"],
        "runtime",
    )
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    check(tok.truncation is None and tok.padding is None, "tokenizer settings")
    return tok


def freeze(folder):
    spec = inventory()
    tok = tokenizer()
    ids = {k: tok.encode(t).ids for k, t in inputs().items()}
    lock = dict(spec=spec, ids=ids, encoding=digest(ids))
    verify_lock(lock)
    save(folder / "lock.json.gz", lock)
    print("experiment", digest(lock), flush=True)


def verify_lock(lock):
    check(digest(lock["spec"]) == digest(inventory()), "protocol changed")
    check(
        list(lock["ids"]) == list(inputs()) and digest(lock["ids"]) == lock["encoding"],
        "input order",
    )
    for ids in lock["ids"].values():
        check(
            1 <= len(ids) <= 128
            and ids[-1] == 151643
            and all(type(v) is int and 0 <= v < 151669 for v in ids),
            "token range",
        )


def train(folder, lock, tok, model_dir):
    parent = load(V9 / "lock.json.gz")
    records = {}
    with resident(["task"], parent["spec"], model_dir) as (svcs, _, _):
        for k, text in calibration_rows().items():
            ids = tok.encode(text).ids
            check(ids == parent["ids"][k], "previous tokenization")
            out = pack(vector(svcs["task"], ids))
            records[k] = dict(out=out, binding=digest([k, text, ids, out]))
    fit = dict(lock=digest(lock), records=records)
    doc = refit(lock, fit)
    verify_lock(lock)
    save(folder / "shared-fit.json.gz", fit)
    save(folder / "head.json.gz", doc)
    print("shared", doc["selected"], doc["dev"], digest(doc), flush=True)


def refit(lock, fit, prior=None):
    parent = load(V9 / "lock.json.gz")
    check(
        fit["lock"] == digest(lock) and list(fit["records"]) == list(calibration_rows()),
        "fit order",
    )
    features = {}
    for k, t in calibration_rows().items():
        r = fit["records"][k]
        check(r["binding"] == digest([k, t, parent["ids"][k], r["out"]]), "fit row")
        features[k] = unpack(r["out"])
    if prior is None:
        import numpy as np

        rows = samples("train")
        features_train = np.asarray([features[k] for k in rows], dtype=np.float64)
        labels = np.asarray([1 if k.endswith("-chosen") else -1 for k in rows], dtype=np.float64)
        w, b = ridge(features_train, labels)
        head = dict(ask=w.tolist(), bias=float(b))
    else:
        head = prior["head"]
    scores = {
        k: predict(dict(head=head, selected={"threshold": 0}), features[k])[1]
        for k in samples("cal")
    }
    model = dict(head=head, selected=calibrate(scores))
    dev = sum(predict(model, features[k])[0] == k.endswith("-chosen") for k in samples("dev"))
    return dict(**model, dev=dev, scores=scores, source=digest(fit))


def readers(folder, lock, *, recompute=False):
    head = load(folder / "head.json.gz")
    fit = load(folder / "shared-fit.json.gz")
    check(digest(refit(lock, fit, None if recompute else head)) == digest(head), "head drift")
    return models()[0]["arms"], dict(**load(V9 / "heads.json.gz")["arms"], task=head)


def one(c, kind, names, heads, tok, services):
    calls = []

    def judge(text, field):
        first = field in ("request", "background")
        i = int(not first)
        name = names[i]
        obs = measure(services[name], name, tok, text, first, heads[i].get(name))
        calls.append(obs)
        return obs["value"]

    start = time.perf_counter()
    trace = ticket(c, kind, judge)
    return dict(ms=elapsed(start), calls=calls, trace=trace)


def replay(c, kind, names, heads, lock, row):
    idx = 0
    calls = row["calls"]

    def judge(text, field):
        nonlocal idx
        i = int(field not in ("request", "background"))
        name = names[i]
        check(idx < len(calls), "missing observation")
        r = calls[idx]
        idx += 1
        return verify_call(r, name, text, heads[i].get(name), lock["ids"][c.key + "-" + field])

    trace = ticket(c, kind, judge)
    check(
        idx == len(calls) == len(trace["calls"]) and digest(trace) == digest(row["trace"]),
        "trajectory",
    )
    check(number(row["ms"]) and row["ms"] >= sum(v["ms"] for v in calls), "elapsed")
    return trace


def validate_doc(doc, lock, heads, route, phase):
    names = ROUTES[route]
    identity = digest([digest(lock), digest(heads), route, phase])
    check(
        doc["id"] == identity
        and doc["summary"] == digest({k: v for k, v in doc.items() if k != "summary"}),
        "run binding",
    )
    check(
        set(doc["startup"]) == set(names)
        and all(number(row[k]) for row in doc["startup"].values() for k in ("ready", "warm")),
        "startup",
    )
    check(type(doc["peak"]) is int and doc["peak"] > 0, "memory")
    sequence = order(phase)
    check(list(doc["rows"]) == [c.key + "-" + k for c, k in sequence], "order")
    for c, kind in sequence:
        key = c.key + "-" + kind
        row = doc["rows"][key]
        check(
            row["binding"] == digest([identity, key, row["trace"], row["ms"], row["calls"]]),
            "ticket binding",
        )
        replay(c, kind, names, heads, lock, row)


def collect(folder, model_dir, lock, heads, tok, route, phase):
    dest = folder / f"{route}-{phase}.json.gz"
    if dest.exists():
        validate_doc(load(dest), lock, heads, route, phase)
        print("verified existing", dest.name, flush=True)
        return
    names = ROUTES[route]
    identity = digest([digest(lock), digest(heads), route, phase])
    rows: dict[str, Any] = {}
    spec = load(V9 / "lock.json.gz")["spec"]
    with resident(names, spec, model_dir) as (services, startup, memory):
        peak = memory()
        for i, (c, k) in enumerate(order(phase), 1):
            key = c.key + "-" + k
            row = one(c, k, names, heads, tok, services)
            rows[key] = dict(
                **row, binding=digest([identity, key, row["trace"], row["ms"], row["calls"]])
            )
            peak = max(peak, memory())
            if i % 36 == 0:
                print(phase, route, i, flush=True)
    doc = dict(
        id=identity,
        rows=rows,
        peak=peak,
        startup=startup,
        system=[
            platform.system(),
            platform.python_version(),
            platform.machine(),
            platform.processor(),
        ],
    )
    doc["summary"] = digest(doc)
    verify_lock(lock)
    validate_doc(doc, lock, heads, route, phase)
    save(dest, doc)
    print("captured", dest.name, digest(doc), flush=True)


def run(phase, folder, model_dir):
    limit_threads()
    if phase == "freeze":
        freeze(folder)
        return
    lock = load(folder / "lock.json.gz")
    verify_lock(lock)
    if phase == "refit":
        readers(folder, lock, recompute=True)
        print("matched shared encoder head")
        return
    tok = tokenizer()
    check(lock["ids"] == {k: tok.encode(t).ids for k, t in inputs().items()}, "tokenization")
    if phase == "fit":
        train(folder, lock, tok, model_dir)
        return
    heads = readers(folder, lock, recompute=True)
    for name in list(ROUTES)[:: 1 if phase == "first" else -1]:
        collect(folder, model_dir, lock, heads, tok, name, phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "fit", "refit", *PHASES))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--models", type=Path, default=OUT)
    args = p.parse_args()
    run(args.phase, args.folder, args.models)
