"""Frozen comparison of component designs. The default command only replays local evidence."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_components_book import Listing
from scripts.refund_field import Inventory, counts, encoding, outcome, run_ticket
from scripts.refund_field_eval import LIMIT, paths, run
from scripts.refund_field_score import paired
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FIELD_CRLF, ROOT, prior_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_spec import Design, SpecAgent, Specification
from scripts.refund_spec_cases import cases
from scripts.refund_supervised import SupervisedAgent
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

DATA = ROOT / "evidence/spec"
OLD = DATA / "inputs.json.gz"
OBSERVED = DATA / "observations.json.gz"
LOCK = DATA / "retest-lock.json.gz"
REPORT = DATA / "retest.json.gz"


def exported(path):
    # The first instrument was frozen in an LF-only source export. Accept only a
    # completely CRLF checkout of the three known paths as equivalent.
    if path.parent == ROOT / "llmguard" and path.name in FIELD_CRLF:
        data = path.read_bytes()
        if b"\r" in data:
            lf = data.replace(b"\r\n", b"\n")
            require(b"\r" not in lf and lf.replace(b"\n", b"\r\n") == data, "mixed EOL")
            return hashlib.sha256(lf).hexdigest()
    return prior_sha(path)


def dependencies(*, checkout=False):
    old = unpack(OLD)
    found = dict(
        release=paths(exported),
        runner=sha(DATA / "controls.py.txt"),
        plan=sha(DATA / "PLAN.md"),
        tokenizer=FILES["tokenizer.json"][1],
    )
    require(found == old["inputs"], "initial dependencies changed")
    return dict(
        baseline=sha(OLD),
        observations=sha(OBSERVED),
        inputs={
            name: (sha if checkout else prior_sha)(ROOT / name)
            for name in (
                "scripts/refund_spec.py",
                "scripts/refund_spec_cases.py",
                "scripts/refund_spec_eval.py",
                "docs/refund-spec-plan.md",
            )
        },
    )


def describe(specs):
    return [dict(listing=asdict(s.listing), part=s.part, design=s.design.value) for s in specs]


def freeze(base):
    from tokenizers import Tokenizer

    tok = base / "tokenizer.json"
    require(not LOCK.exists() and sha(tok) == FILES[tok.name][1], "pinned tokenizer required")
    tokenizer = Tokenizer.from_file(str(tok))
    require(tokenizer.truncation is tokenizer.padding is None, "tokenizer changed")
    inv, specs, items = cases()
    seen = {e["title"] for s in unpack(OLD)["suites"].values() for e in s["inventory"]["entries"]}
    require(not seen.intersection(e.title for e in inv.entries), "reused titles")
    for item in items.values():
        r = Case(**item["row"])
        e = tokenizer.encode(r.text)
        item.update(encoded=[e.ids, e.offsets], binding=digest([r.text, e.ids, e.offsets]))
        encoding(r, item)
    plan = dict(
        checkout=True,
        files=dependencies(checkout=True),
        specifications=describe(specs),
        items=items,
    )
    compress(LOCK, plan)
    require(digest(plan) == digest(unpack(LOCK)), "serialization drift")
    print("Frozen", len(items), sha(LOCK))


def verified():
    doc = unpack(LOCK)
    inv, specs, rows = cases()
    require(
        doc["files"] == dependencies(checkout=doc.get("checkout") is True)
        and digest(doc["specifications"]) == digest(describe(specs))
        and list(rows) == list(doc["items"]),
        "retest inputs changed",
    )
    for key, expected in rows.items():
        item = doc["items"][key]
        require(
            item == dict(expected, encoded=item["encoded"], binding=item["binding"]), "changed row"
        )
        encoding(Case(**item["row"]), item)
    return inv, specs, doc["items"]


def first(name):
    doc = unpack(OLD)["suites"][name]
    rows = doc["inventory"]["entries"]
    entries = tuple(Listing(r["order"], r["title"], r["revision"], tuple(r["parts"])) for r in rows)
    special = {d["title"] for d in unpack(OLD)["suites"]["explicit"]["inventory"]["entries"]}
    specs = tuple(
        Specification(e, e.parts[0], Design.BREAKAWAY if e.title in special else Design.DURABLE)
        for e in entries
    )
    return Inventory(entries), specs, doc["items"]


def summarize(decisions):
    metrics = {}
    failed = []
    for lang in ("zh", "en", "all"):
        rows = [v for v in decisions.values() if lang == "all" or lang == v["lang"]]
        before, after = [counts((r["label"], r[k]) for r in rows) for k in ("before", "after")]
        reach = {}
        for label in ("positive", "negative"):
            arrived = [r["group"] for r in rows if r["checked"] and r["label"] == label]
            reach[label] = dict(rows=len(arrived), businesses=len(set(arrived)))
        early = {
            r["group"]
            for r in rows
            if r["design"] == Design.BREAKAWAY.value
            and r["label"] == "positive"
            and r["after"]["written"]
        }
        interval = paired([dict(r, dual=r["before"], screened=r["after"]) for r in rows])
        metrics[lang] = dict(
            before=before, after=after, reached=reach, early=len(early), paired=interval
        )
        if lang == "all":
            continue
        if after["mistakes"] or after["proposals"]:
            failed.append(lang + "/wrong")
        if 5 * after["correct"] < 4 * before["correct"] or not after["correct"]:
            failed.append(lang + "/retention")
        if len(early) < 3:
            failed.append(lang + "/premature")
        for key, measure in reach.items():
            if measure["businesses"] < 3:
                failed.append(lang + "/" + key)
    return dict(metrics=metrics, failed=failed, decisions=decisions)


def evaluate(suite, *, reader=None, saved=None, original=False):
    require((reader is None) != (saved is None), "one observation required")
    inv, specs, items = suite
    if saved is not None:
        require(list(saved) == list(items), "incomplete observations")
    policy = {s.listing.order: s.design.value for s in specs}

    def agent(cls, offline=True, **kwargs):
        return cls(
            Origin.CUSTOMER, catalog=inv.catalog(), book=inv.book(), offline=offline, **kwargs
        )

    actual = agent(SpecAgent, offline=reader is None, specifications=specs)
    preview = agent(SpecAgent, specifications=specs)
    missing = agent(SpecAgent, specifications=())
    baseline = agent(SupervisedAgent)
    decisions = {}
    records = {}
    for key, item in items.items():
        r = Case(**item["row"])
        code = encoding(r, item)
        new = run_ticket(
            actual, r, code, reader=reader, record=saved[key] if saved is not None else None
        )
        old = run_ticket(baseline, r, code, record=new)
        if saved is not None:
            require(digest(old if original else new) == digest(saved[key]), "trace drift " + key)
        shown = run_ticket(preview, r, code, record=new, write=False)
        unknown = run_ticket(missing, r, code, record=new)
        require(
            digest(shown) == digest({k: v for k, v in new.items() if k != "question"})
            and unknown["action"] not in ("ask", "propose")
            and (
                new["action"] == old["action"]
                or (old["action"] in ("ask", "propose") and new["action"] == "review")
            )
            and all(
                (d["calls"], d["tokens"], d.get("position_binding"))
                == (new["calls"], new["tokens"], new.get("position_binding"))
                for d in (unknown, old)
            ),
            "unexpected host action " + key,
        )
        decisions[key] = dict(
            lang=r.lang,
            group=r.group,
            label=item["label"],
            design=policy[r.order],
            checked="specification" in new,
            before=outcome(old),
            after=outcome(new),
            missing=outcome(unknown),
        )
        records[key] = new
    return records, summarize(decisions)


def validate_runtime(stats):
    runtime(stats)
    require(stats["batch_threads"] == 2 and stats["pooling"] == "none", "wrong Q8 mode")


def history():
    original = unpack(OBSERVED, LIMIT)
    validate_runtime(original["runtime"])
    require(original["lock"] == sha(OLD), "changed control lock")
    reports = {}
    for name in ("explicit", "catalogue"):
        suite = first(name)
        trial = original["suites"][name]
        timing = trial["elapsed_ns"]
        require(
            list(timing) == list(suite[2])
            and all(type(t) is int and t > 0 for t in timing.values()),
            "timing mismatch",
        )
        _, old, _ = run(name, (suite[0], suite[2]), saved=trial["records"])
        require(digest(old) == digest(trial["report"]), "original results changed")
        _, reports[name] = evaluate(suite, saved=trial["records"], original=True)
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("check", "freeze", "measure"), default="check", nargs="?")
    p.add_argument("--output", type=Path, default=REPORT)
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args.base)
        verified()
        return
    suite = verified()
    historical = history()
    if args.action == "measure":
        require(not args.output.exists(), "choose a fresh destination")
        with encoder(args.cpu, args.base, args.server) as reader:
            records, report = evaluate(suite, reader=reader)
        data = dict(
            lock=sha(LOCK), runtime=reader.stats, records=records, report=report, history=historical
        )
        compress(args.output, data)
        require(digest(unpack(args.output, LIMIT)) == digest(data), "storage drift")
    doc = unpack(args.output, LIMIT)
    validate_runtime(doc["runtime"])
    require(
        doc["lock"] == sha(LOCK) and digest(doc["history"]) == digest(historical), "binding drift"
    )
    _, report = evaluate(suite, saved=doc["records"])
    require(digest(doc["report"]) == digest(report), "report drift")
    if args.output.resolve() != REPORT.resolve():
        reference = unpack(REPORT, LIMIT)
        for key in ("report", "history", "records", "lock"):
            require(digest(reference[key]) == digest(doc[key]), "reference drift")
    for name, result in [*historical.items(), ("retest", report)]:
        for lang, m in result["metrics"].items():
            b, a = m["before"], m["after"]
            print(
                name,
                lang,
                b["correct"],
                a["correct"],
                b["mistakes"],
                a["mistakes"],
                a["calls"],
                m["early"],
                m["reached"],
                flush=True,
            )
    print("Retest failed criteria", report["failed"], flush=True)


if __name__ == "__main__":
    main()
