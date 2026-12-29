"""Recombine study-ten business names and opening frames. Diagnostic only."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_clarify_collect import ROOT, check, digest, load, save, unpack
from scripts.refund_clarify_reply_eval import predict
from scripts.refund_gguf import limit_threads
from scripts.refund_v10_collect import FOLDER, V9, tokenizer
from scripts.refund_v10_data import LANGS, NAMES, masked, scenes
from scripts.refund_v10_demo import models_checked
from scripts.refund_v10_live import PHASES, measure, resident, verify_call

STUDY = ROOT / "evidence/amount-v10-opening"
PLAN = ROOT / "docs/refund-v10-opening-plan.md"
MODELS = ("base", "task")
SEED = 101211


def items():
    names = [line.split("|") for line in NAMES.strip().splitlines()]
    original = {c.key: c for c in scenes()}
    values = []
    for frame in range(4):
        for lang in LANGS:
            for kind in ("request", "background"):
                source = original[f"P{frame:02}-{lang}"].messages[kind]
                (index,) = [j for j, n in enumerate(names[frame]) if source.count(n) == 1]
                for n, pair in enumerate(names):
                    subject = f"P{n:02}-{lang}"
                    text = masked(source.replace(names[frame][index], pair[index]))
                    anchor = frame == n % 4
                    check(anchor == (text == masked(original[subject].messages[kind])), "anchor")
                    values.append(
                        dict(
                            key=f"{subject}-F{frame}-{kind}",
                            subject=subject,
                            frame=frame,
                            lang=lang,
                            kind=kind,
                            name=pair[index],
                            text=text,
                            anchor=anchor,
                        )
                    )
    check(len({v["text"] for v in values}) == len(values) == 288, "crossed coverage")
    random.Random(SEED).shuffle(values)
    return {v["key"]: v for v in values}


def protocol(cases, lock, heads, report):
    return digest(
        [
            sha(PLAN),
            sha(Path(__file__)),
            digest(lock),
            digest(heads),
            digest(report),
            sha(ROOT / "evidence/clarify-v2/lock.json.gz"),
            MODELS,
            PHASES,
            SEED,
            list(cases.values()),
        ]
    )


def validate_lock(info, cases, parent, study):
    check(info["study"] == study and info["binding"] == digest([study, info["ids"]]), "protocol")
    check(list(info["ids"]) == list(cases), "input order")
    prior = load(ROOT / "evidence/clarify-v2/lock.json.gz")
    training = [
        tuple(r["tokens"])
        for k, r in prior["records"].items()
        if k.startswith(("dev-", "train-")) and r.get("tokens")
    ]
    check(len(training) == 432, "training records")
    old = set(training)
    for k, record in cases.items():
        ids = info["ids"][k]
        check(
            1 <= len(ids) <= 128
            and ids[-1] == 151643
            and all(type(i) is int and 0 <= i < 151669 for i in ids),
            "tokens",
        )
        check(tuple(ids) not in old, "training overlap")
        if record["anchor"]:
            check(ids == parent["ids"][record["subject"] + "-" + record["kind"]], "original tokens")


def verify_doc(doc, info, cases, name, phase, head):
    check(name in MODELS and phase in PHASES, "condition")
    sig = digest([digest(info), name, phase])
    order = list(cases) if phase == "first" else list(reversed(cases))
    check(doc["id"] == sig and list(doc["rows"]) == order, "observation order")
    for k, row in doc["rows"].items():
        obs = row["observation"]
        ids = info["ids"][k]
        check(row["binding"] == digest([sig, k, ids, obs]), "observation binding")
        verify_call(obs, name, cases[k]["text"], head, ids)


def collect(dest, info, cases, heads, tok):
    spec = load(V9 / "lock.json.gz")["spec"]
    for phase in PHASES:
        for name in MODELS if phase == "first" else reversed(MODELS):
            path = dest / f"{name}-{phase}.json.gz"
            head = heads[0][name]
            if path.exists():
                verify_doc(load(path), info, cases, name, phase, head)
                print("Verified existing", path.name, flush=True)
                continue
            sig = digest([digest(info), name, phase])
            rows = {}
            with resident([name], spec) as (services, _, _):
                for k in cases if phase == "first" else reversed(cases):
                    ids = info["ids"][k]
                    obs = measure(services[name], name, tok, cases[k]["text"], True, head)
                    rows[k] = dict(observation=obs, binding=digest([sig, k, ids, obs]))
                    if len(rows) % 72 == 0:
                        print(phase, name, len(rows), flush=True)
            doc = dict(id=sig, rows=rows)
            verify_doc(doc, info, cases, name, phase, head)
            save(path, doc)
            print("Saved", path.name, digest(doc), flush=True)


def summarize(rows):
    check(len(rows) == 288 and len({r["key"] for r in rows}) == 288, "incomplete")
    groups: dict[tuple[int, str, str], list[bool]] = {}
    for r in rows:
        group = (r["frame"], r["lang"], r["kind"])
        groups.setdefault(group, []).append(r["correct"])
    check(len(groups) == 24 and all(len(v) == 12 for v in groups.values()), "grouping")
    return dict(
        correct=sum(r["correct"] for r in rows),
        full=sum(all(g) for g in groups.values()),
        mixed=sum(any(g) and not all(g) for g in groups.values()),
        failed=sum(not any(g) for g in groups.values()),
        languages={
            lang: {
                kind: sum(not r["correct"] for r in rows if r["lang"] == lang and r["kind"] == kind)
                for kind in ("request", "background")
            }
            for lang in LANGS
        },
        original=sum(r["correct"] for r in rows if r["anchor"]),
        drift=[r["key"] for r in rows if r["anchor"] and r["prior"] != r["value"]],
    )


def evaluate(dest, info, cases, heads, parent_report):
    results = {}
    rows = []
    sources = {}
    for name in MODELS:
        head = heads[0][name]
        route = "shared" if name == "task" else "base"
        values = {}
        stats = {}
        for phase in PHASES:
            original = load(FOLDER / f"{route}-{phase}.json.gz")
            check(
                digest(original) == parent_report["results"][phase]["arms"][route]["source"],
                "original",
            )
            doc = load(dest / f"{name}-{phase}.json.gz")
            verify_doc(doc, info, cases, name, phase, head)
            sources[name + "-" + phase] = digest(doc)
            run = []
            for k, row in doc["rows"].items():
                c = cases[k]
                obs = row["observation"]
                value = obs["value"]
                score = predict(head, unpack(obs["out"]))[1]
                prior = None
                if c["anchor"]:
                    branch = "chosen" if c["kind"] == "request" else "background"
                    first = original["rows"][c["subject"] + "-" + branch]["calls"][0]
                    check(
                        first["visible"] == obs["visible"] and first["model"] == name,
                        "anchor input",
                    )
                    prior = first["value"]
                run.append(
                    dict(
                        **c,
                        model=name,
                        phase=phase,
                        prior=prior,
                        score=score,
                        threshold=head["selected"]["threshold"],
                        value=value,
                        correct=value == int(c["kind"] == "request"),
                        ms=obs["ms"],
                    )
                )
            stats[phase] = summarize(run)
            values[phase] = {r["key"]: r["value"] for r in run}
            rows.extend(run)
        results[name] = dict(
            **stats, changed=[k for k in cases if values["first"][k] != values["repeat"][k]]
        )
    return dict(lock=digest(info), sources=sources, results=results), rows


def run(mode, dest, out):
    parent, heads, report = models_checked()
    cases = items()
    study = protocol(cases, parent, heads, report)
    path = dest / "lock.json.gz"
    if mode in ("freeze", "capture"):
        limit_threads()
        tok = tokenizer()
        ids = {k: tok.encode(v["text"]).ids for k, v in cases.items()}
        if mode == "freeze":
            info = dict(study=study, ids=ids, binding=digest([study, ids]))
            validate_lock(info, cases, parent, study)
            save(path, info)
            print("Frozen", digest(info))
            return
    info = load(path)
    validate_lock(info, cases, parent, study)
    if mode == "capture":
        check(info["ids"] == ids, "tokenization")
        collect(dest, info, cases, heads, tok)
        return
    result, rows = evaluate(dest, info, cases, heads, report)
    target = dest / "report.json.gz"
    if mode == "report":
        save(target, result)
    else:
        check(digest(result) == digest(load(target)), "opening report drift")
    if mode == "export":
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), result["results"], digest(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "capture", "report", "verify", "export"))
    p.add_argument("--folder", type=Path, default=STUDY)
    p.add_argument("--output", type=Path, default=ROOT / "output/amount-v10/v10-openings.csv")
    args = p.parse_args()
    run(args.mode, args.folder, args.output)
