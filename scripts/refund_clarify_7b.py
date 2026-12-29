"""Post-study zero-shot control. Never use test outcomes to fit or tune a model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from llmguard.providers import ProviderError, SingleCall
from llmguard.runtime import inference
from llmguard.serde import parse
from scripts.qwen_base import sha
from scripts.refund_clarify import FORMAT, SYSTEM
from scripts.refund_clarify_collect import DATA, ROOT, SERVER, check, digest, load, save, verified
from scripts.refund_clarify_data import LABELS, LANGS, Case
from scripts.refund_clarify_demo import HEADS
from scripts.refund_clarify_eval import REPLIES, latency, number, observe, paired, results
from scripts.refund_clarify_stress import DEFAULT, ROLES, examples, inventory
from scripts.refund_clarify_transfer import cases

DEST = ROOT / "evidence/clarify-7b"
WEIGHTS = ROOT / "reports/local-model/contrast7"
PARTS = {
    "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf": "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
    "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf": "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
}
PHASES = ("first", "repeat", "speaker")


def protocol() -> dict[str, Any]:
    parent = verified(DATA)
    heads = load(DATA / "heads.json.gz")
    check(heads["lock"] == digest(parent) and digest(heads) == HEADS, "parent study")
    extra = inventory(parent)
    check(extra == load(DEFAULT / "inputs.json.gz"), "speaker inventory")
    return dict(
        parent=digest(parent),
        heads=HEADS,
        speaker=digest(extra),
        runtime=parent["runtime"],
        model="Qwen/Qwen2.5-7B-Instruct-GGUF",
        revision="bb5d59e06d9551d752d08b292a50eb208b07ab1f",
        parts=PARTS,
        threads=2,
        system=SYSTEM,
        schema=FORMAT,
        max_tokens=6,
        plan=sha(ROOT / "docs/refund-clarify-7b-plan.md"),
        code=sha(Path(__file__)),
        rows={
            k: v["visible"]
            for k, v in {**parent["records"], **extra["records"]}.items()
            if v["eligible"] and k.startswith(("transfer-", "speaker-"))
        },
    )


def subset(stage: str, spec: dict[str, Any]) -> list[Case]:
    check(stage in PHASES, "phase")
    items = examples() if stage == "speaker" else cases("hold")
    rows = [c for c in items if c.key in spec["rows"]]
    check(len(rows) == (216 if stage == "speaker" else 288), "wrong call budget")
    check(all(digest(c.visible()) == spec["rows"][c.key] for c in rows), "masked input")
    return rows[::-1] if stage == "repeat" else rows


def request(model, text: str):
    meter = SingleCall(model)
    start = time.perf_counter()
    try:
        raw = meter.generate(text, system=SYSTEM, max_tokens=6, schema=FORMAT)
        choice = parse(raw)
        check(type(choice) is int and 0 <= choice <= 4, "label")
    except (ProviderError, ValueError):
        choice = None
    return dict(out=choice, usage=meter.usage, ms=round((time.perf_counter() - start) * 1000, 4))


def collect(folder: Path, spec: dict[str, Any], stage: str) -> None:
    import psutil

    from scripts.refund_gguf import limit_threads

    limit_threads()
    target = folder / f"{stage}.json.gz"
    if target.exists():
        raise FileExistsError(target)
    check(sha(SERVER) == spec["runtime"], "server")
    for filename, expected in PARTS.items():
        check(sha(WEIGHTS / filename) == expected, "wrong 7B shard")
    items = subset(stage, spec)
    client = psutil.Process()
    before = set(client.children())
    peak = 0
    identity = digest(spec)
    records = {}
    start = time.perf_counter()
    with inference(SERVER, WEIGHTS / next(iter(PARTS)), threads=2) as model:
        ready = round(1000 * (time.perf_counter() - start), 3)
        check(request(model, "hello")["out"] is not None, "warmup")
        (server,) = [
            p
            for p in client.children()
            if p not in before and p.name().lower() == SERVER.name.lower()
        ]
        for i, c in enumerate(items, 1):
            row = request(model, c.visible())
            mem = server.memory_info()
            peak = max(peak, getattr(mem, "peak_wset", mem.rss))
            records[c.key] = dict(**row, binding=digest([identity, stage, c.key, row]))
            if i % 24 == 0:
                print(stage, i, len(items), round(row["ms"]), peak, flush=True)
    check(protocol() == spec, "changed study")
    save(
        target,
        dict(lock=identity, stage=stage, ready_ms=ready, server_peak_bytes=peak, records=records),
    )


def validate(doc: dict[str, Any], spec: dict[str, Any], stage: str) -> None:
    identity = digest(spec)
    check(
        doc["lock"] == identity
        and doc["stage"] == stage
        and number(doc["ready_ms"])
        and type(doc["server_peak_bytes"]) is int
        and doc["server_peak_bytes"] > 0,
        "collection",
    )
    records = doc["records"]
    check(list(records) == [c.key for c in subset(stage, spec)], "incorrect order")
    for k, r in records.items():
        payload = {a: r[a] for a in ("out", "usage", "ms")}
        choice = r["out"]
        usage = r["usage"]
        check(
            r == dict(**payload, binding=digest([identity, stage, k, payload])) and number(r["ms"]),
            "changed observation",
        )
        check(choice is None or (type(choice) is int and 0 <= choice <= 4), "invalid choice")
        check(
            (choice is None and usage is None)
            or (
                type(usage) is list
                and len(usage) == 2
                and all(type(i) is int and 0 < i <= 2048 for i in usage)
                and usage[1] <= 6
            ),
            "token budget",
        )


def replay(folder: Path, spec: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for stage in PHASES:
        doc = load(folder / f"{stage}.json.gz")
        validate(doc, spec, stage)
        rows = []
        for c in examples() if stage == "speaker" else cases("hold"):
            choice = doc["records"].get(c.key, {}).get("out")
            state = observe(c, "general", choice)
            check(state["called"] == (c.key in doc["records"]), c.key)
            replies = {}
            if stage != "speaker" and state["actual"] in LABELS and state["actual"] == c.expected:
                replies = {k: observe(c, "general", choice, follow=k) for k in REPLIES}
            rows.append(
                dict(
                    key=c.key,
                    group=c.group,
                    lang=c.lang,
                    expected=c.expected,
                    choice=choice,
                    replies=replies,
                    **state,
                )
            )
        section = dict(source=digest(doc), timing=latency(doc, len(rows)), rows=rows)
        if stage == "speaker":
            hits = {r["key"]: r["actual"] == r["expected"] for r in rows}
            section["triples"] = sum(
                all(hits[g + "-" + role] for role in ROLES) for g in {c.group for c in examples()}
            )
            section["role_correct"] = {
                role: sum(v for k, v in hits.items() if k.endswith("-" + role)) for role in ROLES
            }
            section["invalid"] = sum(r["choice"] is None for r in rows)
            section["wrong_tool"] = sum(r["actual"] in ("lookup", "refund") for r in rows)
        else:
            section.update(
                overall=results(rows),
                by_lang={lang: results([r for r in rows if r["lang"] == lang]) for lang in LANGS},
            )
        report[stage] = section
        print(stage, {k: v for k, v in section.items() if k not in ("rows", "by_lang", "source")})
    first = report["first"]["rows"]
    repeat = report["repeat"]["rows"]
    check([r["key"] for r in first] == [r["key"] for r in repeat], "mismatched trials")
    report["changes"] = {
        k: sum(a[k] != b[k] for a, b in zip(first, repeat, strict=True))
        for k in ("choice", "actual", "events")
    }
    prior = load(DATA / "report.json.gz")
    check(prior["lock"] == spec["parent"] and prior["heads"] == HEADS, "unbound reference")
    report["task_vs_7b"] = paired(prior["arms"]["task"]["trials"]["first"], first)
    print(report["changes"], report["task_vs_7b"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("freeze", *PHASES, "report", "verify"), default="verify", nargs="?"
    )
    parser.add_argument("--folder", type=Path, default=DEST)
    cfg = parser.parse_args()
    lock = cfg.folder / "lock.json.gz"
    spec = protocol()
    if cfg.action == "freeze":
        save(lock, spec)
        print(digest(spec), len(spec["rows"]))
        return
    check(spec == load(lock), "source or protocol changed")
    if cfg.action in PHASES:
        collect(cfg.folder, spec, cfg.action)
        return
    result = replay(cfg.folder, spec)
    target = cfg.folder / "report.json.gz"
    if cfg.action == "report":
        save(target, result)
    check(digest(load(target)) == digest(result), "report drift")


if __name__ == "__main__":
    main()
