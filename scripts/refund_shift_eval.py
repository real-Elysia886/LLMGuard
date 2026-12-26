"""Freeze the held-out cases, capture a single live pass, or replay the five policies."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger
from llmguard.serde import parse
from scripts.qwen_base import FILES, sha
from scripts.refund_agent import AgentContext
from scripts.refund_deploy import FROZEN, latency
from scripts.refund_eval import read, write
from scripts.refund_inquiries import MODEL as STUDENT
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift import ARMS, CUT, LOCK, Shared, ShiftAgent
from scripts.refund_shift_data import CLINC, DATA, ROOT, audit, evaluation, fitting
from scripts.refund_shift_fit import CONFIG, MODEL, VECTORS, Semantic, encoder_for, vectors

PLAN = DATA / "refund-shift-lock.json"
TRIAL = DATA / "refund-shift-live.json.gz"
REPORT = DATA / "refund-shift-report.json"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def compress(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf8"
    )
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        f.write(data)


def load(path):
    with gzip.open(path, "rb") as f:
        return parse(f.read(16 * 1024 * 1024).decode("utf8"))


def totals(rows, records, arm):
    by = {r.key: records[r.key]["arms"][arm]["action"] for r in rows}

    def keys(kind, action):
        return [r.key for r in rows if (kind is None or r.kind == kind) and by[r.key] == action]

    good = keys("request", "propose")
    asks = keys("request", "ask")
    bad = [k for k in keys(None, "propose") if k not in good]
    wrong_ask = [k for k in keys(None, "ask") if k not in asks]
    return dict(
        n=len(rows),
        positive=sum(r.gold for r in rows),
        correct=len(good),
        wrong=len(bad),
        asked=len(asks),
        other_asks=len(wrong_ask),
        withdraw_asks=len(keys("withdraw", "ask")),
        review=len(keys(None, "review")),
        stop=len(keys(None, "stop")),
        calls=sum(
            records[r.key]["plan"]["path"] == "needs_review"
            if arm == "v3"
            else records[r.key]["plan"]["need"]
            for r in rows
        ),
    )


def development():
    cases, x, data = vectors(VECTORS, CONFIG)
    agent = ShiftAgent()
    models = read(MODEL)["models"]
    a, b = Semantic(models["local"]), Semantic(models["open"])
    first = data["source"]["rows"][0]
    outputs = {}
    for r, v, c in list(zip(cases, x, data["records"], strict=True))[first:]:
        plan, _ = agent.plan(r.message, lambda text, n=c["n"]: [0] * n)
        score = (
            dict(binary=c["raw"], local=a.classify(v), open=b.classify(v)) if plan["need"] else None
        )
        outputs[r.key] = dict(plan=plan, arms=agent.results(plan, score))
    return {arm: totals(cases[first:], outputs, arm) for arm in ARMS}


def manifest(lengths):
    expected = {r.key for rows in evaluation().values() for r in rows}
    require(
        set(lengths) == expected and all(type(n) is int and n >= 1 for n in lengths.values()),
        "lengths",
    )
    sources = [
        CLINC,
        LOCK,
        FROZEN,
        STUDENT,
        MODEL,
        CONFIG,
        VECTORS,
        *(ROOT / "scripts" / f"refund_shift{suffix}.py" for suffix in ("", "_fit", "_data")),
    ]
    return dict(
        schema="llmguard.shift.v1",
        files={p.name: sha(p) for p in sources},
        data=audit(),
        cuts=CUT,
        development=development(),
        lengths=lengths,
        goal=dict(
            correct_or_ask="increase",
            wrong=0,
            withdraw_asks=0,
            mixed="fewer unqualified proposals",
            p95_ms=500,
            threads=2,
            max_calls=1,
        ),
    )


def freeze(base):
    from tokenizers import Tokenizer

    tok = base / "tokenizer.json"
    require(sha(tok) == FILES["tokenizer.json"][1], "tokenizer version")
    lexer = Tokenizer.from_file(str(tok))
    require(lexer.truncation is None, "truncation")
    lengths = {
        r.key: len(lexer.encode(r.text).ids) for group in evaluation().values() for r in group
    }
    plan = manifest(lengths)
    write(PLAN, plan)
    print(plan["development"], plan["data"])


def verified():
    p = read(PLAN)
    require(digest(p) == digest(manifest(p["lengths"])), "changed experiment")
    return p


def one(agent, r, n, tokenize, infer):
    def encode(text):
        ids = tokenize(text)
        require(
            text == r.text and len(ids) == (n if n <= 128 else 0), "unmasked or truncated query"
        )
        return ids

    with Ledger() as host:
        host.register(Ticket("T", r.order, r.cents), Order(r.order, 10000))
        host.receive("T")
        start = time.perf_counter_ns()
        record = agent.observe(host, "T", r.message, encode, infer)
        elapsed = round((time.perf_counter_ns() - start) / 1e6, 4)
        require(host.counts() == (1, 0), "model changed ticket")
        return dict(record, ms=elapsed)


def measure(args):
    require(not args.output.exists(), "provide a fresh trial path")
    p = verified()
    agent = ShiftAgent()
    records = {}
    journal = args.journal or args.output.with_suffix(".partial")
    plan_sha = sha(PLAN)
    if journal.exists():
        for line in journal.read_text(encoding="utf8").splitlines():
            entry = parse(line)
            require(entry["plan"] == plan_sha, "journal for a different experiment")
            if "record" in entry:
                require(entry["key"] not in records, "duplicate result")
                records[entry["key"]] = entry["record"]
    with (
        encoder_for(args.cpu, args.base, args.server) as (enc, binary),
        journal.open("a", encoding="utf8") as out,
    ):
        shared = Shared(enc, binary)
        probe = next(iter(read(FROZEN)["calibration"].items()))
        from scripts.refund_data import rows

        example = next(r for r in rows("dev") if r.key == probe[0])
        require(
            abs(shared(enc.tokens(example.text))["binary"] - probe[1]["lora"]) < 1e-5,
            "binary probe",
        )
        for name, group in evaluation().items():
            for r in group:
                if r.key in records:
                    continue
                errors = []

                def monitored(ids, errors=errors):
                    try:
                        return shared(ids)
                    except (OSError, RuntimeError, ValueError, ArithmeticError, TypeError) as exc:
                        errors.append(type(exc).__name__)
                        if isinstance(exc, RuntimeError) and str(exc).startswith(
                            "resource stop at "
                        ):
                            errors.append(str(exc))
                        raise

                row = one(agent, r, p["lengths"][r.key], enc.tokens, monitored)
                item = dict(plan=plan_sha, key=r.key, runtime=enc.stats)
                if row["reason"] == "model_failure":
                    print(
                        json.dumps(dict(item, interrupted=row, errors=errors)), file=out, flush=True
                    )
                    raise RuntimeError(f"model unavailable at {r.key}, kept partial results")
                records[r.key] = row
                print(json.dumps(dict(item, record=row)), file=out, flush=True)
            print(
                name, len(group), "calls", sum(records[r.key]["calls"] for r in group), flush=True
            )
        history = [parse(line) for line in journal.read_text(encoding="utf8").splitlines()]
        successful = [i["runtime"] for i in history if "record" in i]
        stats = enc.stats.copy()
        for key, reduce in [
            ("minimum_available_mib", min),
            ("client_peak_mib", max),
            ("server_peak_mib", max),
        ]:
            stats[key] = reduce(s[key] for s in successful)
        live = dict(
            plan=plan_sha,
            runtime=stats,
            records=records,
            starts=sorted({s["ready_ms"] for s in successful}),
            interruptions=[i for i in history if "interrupted" in i],
        )
    compress(args.output, live)
    print("Saved", args.output, enc.stats)


def verify_records(live, p):
    stats = live["runtime"]
    require(
        live["plan"] == sha(PLAN)
        and stats["threads"] == 2
        and stats["minimum_available_mib"] >= 1024
        and all(stats[k] == read(FROZEN)["runtime"][k] for k in ("server", "tokenizers")),
        "runtime",
    )
    agent = ShiftAgent()
    records = live["records"]
    require(set(records) == set(p["lengths"]), "cohort coverage")
    for interrupt in live["interruptions"]:
        item = interrupt["interrupted"]
        require(
            interrupt["key"] in records
            and interrupt["plan"] == live["plan"]
            and item["reason"] == "model_failure"
            and item["action"] == "review"
            and item["calls"] == 1
            and item["tokens"] == records[interrupt["key"]]["tokens"]
            and item["ms"] > 0,
            "invalid interruption",
        )
    for group in evaluation().values():
        for r in group:
            n = p["lengths"][r.key]
            record = records[r.key]

            def encode(text, n=n, row=r):
                require(text == row.text, "wrong text")
                return [0] * n if n <= 128 else []

            plan, ids = agent.plan(r.message, encode)
            score = record.get("score")
            require(plan["need"] == (score is not None), r.key)
            variants = agent.results(plan, score)
            base = agent.router.route(
                r.message, AgentContext(), encode, lambda ids, score=score: score["binary"]
            )
            require(base["advice"] == variants["v3"]["action"], "baseline " + r.key)
            require(
                variants["guarded"]["action"] != "propose" or base["keep"], "promotion " + r.key
            )
            require(
                type(record["ms"]) in (int, float)
                and math.isfinite(record["ms"])
                and record["ms"] > 0,
                "timing",
            )
            expect = dict(
                **variants["guarded"],
                plan=plan,
                score=score,
                arms=variants,
                calls=int(plan["need"]),
                tokens=len(ids) if plan["need"] else 0,
                ms=record["ms"],
            )
            require(digest(expect) == digest(record), "inconsistent record " + r.key)


def trigrams(text):
    words = re.findall(r"[a-z]+|[一-鿿]", text.casefold())
    return set(zip(words, words[1:], words[2:], strict=False))


def summarize(live):
    p = verified()
    verify_records(live, p)
    records = live["records"]
    report = {}
    known = set().union(*(trigrams(r.text) for s in ("train", "dev") for r in fitting(s)))
    for name, rows in evaluation().items():

        def table(group, records=records):
            return {tag: totals(group, records, tag) for tag in ARMS}

        def times(part, records=records):
            return latency([records[r.key]["ms"] for r in part])

        data = dict(
            arms=table(rows),
            latency=times(rows),
            encoded=times([r for r in rows if records[r.key]["calls"]]),
            reasons=dict(Counter(records[r.key]["reason"] for r in rows)),
            tokens=sum(records[r.key]["tokens"] for r in rows),
            errors={
                arm: [
                    r.key
                    for r in rows
                    if not r.gold and records[r.key]["arms"][arm]["action"] in ("ask", "propose")
                ]
                for arm in ARMS
            },
        )
        if name in ("novel", "regression"):
            data["languages"] = {
                lang: table([r for r in rows if r.lang == lang]) for lang in ("zh", "en")
            }
        if name == "novel":
            data["topics"] = {
                key: table([r for r in rows if r.group == key])
                for key in sorted({r.group for r in rows})
            }
            data["variants"] = {
                str(j): table([r for r in rows if r.key.endswith(str(j))]) for j in range(6)
            }
        if name in ("novel", "raw", "mixed"):
            # For a composite, measure novelty of the external utterance alone.
            origins = evaluation()["raw"] if name == "mixed" else rows
            novel = [
                r for r, orig in zip(rows, origins, strict=True) if trigrams(orig.text) - known
            ]
            data["unseen_trigram"] = table(novel)
        if name == "mixed":
            data["position"] = {
                key: table(rows[j::2]) for j, key in enumerate(("suffix", "prefix"))
            }
        report[name] = data
    new = report["novel"]["arms"]
    m = report["mixed"]["arms"]
    final = new["guarded"]
    gates = dict(
        more=final["correct"] + final["asked"] > new["v3"]["correct"],
        retained=final["correct"] > 0,
        wrong=final["wrong"] == 0,
        withdraw=final["withdraw_asks"] == 0,
        raw=report["raw"]["arms"]["guarded"]["wrong"] == 0,
        mixed=m["guarded"]["wrong"] < m["v3"]["wrong"],
        p95=report["novel"]["latency"]["p95_ms"] < p["goal"]["p95_ms"],
    )
    return dict(trial=digest(live), groups=report, gates=gates, passes=all(gates.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument(
        "action", choices=("freeze", "measure", "summarize", "check"), nargs="?", default="check"
    )
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--journal", type=Path, help="append-only resume file for measure")
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args.base)
    elif args.action == "measure":
        measure(args)
    else:
        report = summarize(load(args.output))
        if args.action == "summarize":
            write(args.report, report)
        else:
            require(digest(report) == digest(read(args.report)), "changed report")
        print(report["gates"])
        for k, v in report["groups"].items():
            print(k, v["arms"]["guarded"], v["latency"])


if __name__ == "__main__":
    main()
