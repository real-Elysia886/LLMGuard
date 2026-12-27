"""Lock inputs, measure real host calls on one two-thread Q8 reader and replay each decision."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_bridge_agent import BridgeAgent
from scripts.refund_bridge_model import MODEL as BRIDGE
from scripts.refund_bridge_model import context_rows
from scripts.refund_eval import read
from scripts.refund_focus import FocusAgent
from scripts.refund_focus_model import MODEL
from scripts.refund_focus_policy import POLICY
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import study_sha
from scripts.refund_q8 import arguments
from scripts.refund_sequence_eval import LOCK as OLD_PLAN
from scripts.refund_sequence_eval import TRIAL
from scripts.refund_sequence_preview import verify
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_data import ROOT
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_collect import headroom, prefix
from scripts.refund_token_eval import WARM
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_replay import measured, metadata, replay
from scripts.refund_token_runtime import checked_offsets, encoder
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

PRIOR = "bridge"
NEW = "focus"
ARMS = (PRIOR, NEW)
SUITES = ("held", "fresh")
MAXIMUM = 160 * 1024**2


def path(name, kind="live"):
    require(name in SUITES, "unknown suite")
    return FOLDER / f"focus-{name}-{kind}.json{'' if kind == 'lock' else '.gz'}"


def sources(name):
    files = [
        ROOT / "docs/refund-focus-plan.md",
        MODEL,
        POLICY,
        BRIDGE,
        OLD_PLAN,
        TRIAL,
        *(
            ROOT / "scripts" / f"refund_{k}.py"
            for k in (
                "focus",
                "focus_eval",
                "focus_policy",
                "focus_model",
                "bridge_agent",
                "bridge_model",
                "sequence",
                "sequence_agreement",
                "sequence_model",
                "token_scope",
                "span_rules",
            )
        ),
    ]
    if name == "fresh":
        from scripts.refund_focus_data import BANK

        files.extend([BANK, ROOT / "scripts/refund_focus_data.py"])
    return {p.relative_to(ROOT).as_posix(): study_sha(p) for p in files}


def suite(name):
    if name == "held":
        from scripts import refund_sequence_services as held

        return [r for r, _ in context_rows()], held
    from scripts import refund_focus_data as data

    return data.cases(), data


def agents(name, *, offline):
    _, data = suite(name)
    opts = dict(catalog=data.catalog(), book=data.book(), offline=offline)
    result: dict[str, FocusAgent | BridgeAgent] = {NEW: FocusAgent(Origin.CUSTOMER, **opts)}
    if name == "fresh":
        result[PRIOR] = BridgeAgent(Origin.CUSTOMER, **opts)
    return result


def order(name, rows):
    for i, r in enumerate(rows):
        arms = (NEW,) if name == "held" else ARMS if (i // 2 + i) % 2 == 0 else ARMS[::-1]
        for arm in arms:
            yield arm + "/" + r.key, arm, r


def codes(rows, base):
    from tokenizers import Tokenizer

    filename = base / "tokenizer.json"
    require(sha(filename) == FILES[filename.name][1], "tokenizer")
    tok = Tokenizer.from_file(str(filename))
    require(tok.truncation is None and tok.padding is None, "input clipping")
    output = {}
    for r in rows:
        t = tok.encode(r.text)
        offsets = checked_offsets(r.text, t.ids, t.offsets)
        output[r.key] = [len(t.ids), digest([r.text, t.ids, offsets])]
    return output


def plan(name, rows, bindings):
    require(
        list(bindings) == [r.key for r in rows]
        and all(1 < n <= 128 and len(h) == 64 for n, h in bindings.values()),
        "token inventory",
    )
    if name == "held":
        ref = read(OLD_PLAN)
        require(
            all([ref["lengths"][k], ref["hashes"][k]] == v for k, v in bindings.items()),
            "changed historical inputs",
        )
    return dict(
        schema="llmguard.focus.trial.v1",
        name=name,
        files=sources(name),
        messages=digest([vars(r) for r in rows]),
        bindings=bindings,
        seed=180927,
        draws=10000,
    )


def locked(name, rows):
    verify(offline=True)
    obj = read(path(name, "lock"))
    require(obj == plan(name, rows, obj["bindings"]), "focus trial changed")
    return obj


def measure(a, name, rows, doc):
    out = a.output or path(name)
    journal = a.journal or Path(f"reports/focus-{name}.jsonl")
    require(not out.exists(), "choose a fresh output")
    stamp = sha(path(name, "lock"))
    bindings = doc["bindings"]
    require(codes(rows, a.base) == bindings, "changed tokenizer")
    jobs = list(order(name, rows))
    keys = [k for k, _, _ in jobs]
    count, run = prefix(journal, stamp, keys)
    if count < len(jobs):
        headroom(2024, a.wait)
        hosts = agents(name, offline=False)
        with encoder(a.cpu, a.base, a.server) as enc, journal.open("a", encoding="utf8") as stream:
            enc.embed(enc.tokens(WARM))
            for i, (k, arm, r) in enumerate(jobs[count:], count + 1):
                headroom(1120, a.wait)
                entry = dict(key=k, plan=stamp, run=str(run + 1), runtime=enc.stats)
                n, h = bindings[r.key]
                d = measured(enc, hosts[arm], r, n, stream, entry)
                if d["calls"]:
                    t = d["sequence"]
                    require(digest([r.text, t["ids"], t["offsets"]]) == h, "changed input")
                if i % 200 == 0:
                    print(i, len(keys), enc.stats["minimum_available_mib"], flush=True)
    require(doc == locked(name, rows) and sha(path(name, "lock")) == stamp, "drift during trial")
    records, interruptions, runs = resume(journal, stamp)
    require(list(records) == keys, "missing record")
    compress(
        out,
        dict(
            plan=stamp,
            sequence=digest(keys),
            runs=runs,
            interruptions=interruptions,
            records=records,
        ),
    )
    print(len(keys), "observations", len(interruptions), "interruptions", sha(out), flush=True)


def archive(name, rows, src=None):
    doc = locked(name, rows)
    raw = unpack(src or path(name), MAXIMUM)
    seq = [k for k, _, _ in order(name, rows)]
    metadata(raw, sha(path(name, "lock")), seq)
    require(list(raw["records"]) == seq, "record inventory")
    for k, _, r in order(name, rows):
        d = raw["records"][k]
        if d["calls"]:
            t = d["sequence"]
            n, h = doc["bindings"][r.key]
            require(
                d["calls"] == 1
                and n == d["tokens"]
                and digest([r.text, t["ids"], t["offsets"]]) == h,
                "changed observation",
            )
    return doc, raw


def check(name, rows, src=None):
    doc, raw = archive(name, rows, src)
    hosts = agents(name, offline=True)
    for k, arm, r in order(name, rows):
        rec = raw["records"][k]
        n = doc["bindings"][r.key][0]
        if arm == PRIOR and rec.get("bridge", {}).get("scope", {}).get("hold") == "unknown_part":
            from scripts.refund_bridge_verify import historical_unknown

            historical_unknown(hosts[arm], r, rec, n)
        else:
            replay(hosts[arm], r, rec, n)
    print(name, len(raw["records"]), "replayed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "measure", "check"))
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--journal", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--wait", type=int, default=240)
    a = p.parse_args()
    rows, module = suite(a.suite)
    if a.action == "freeze":
        ref = path(a.suite, "lock")
        doc = plan(a.suite, rows, codes(rows, a.base))
        if not ref.exists():
            save(ref, doc)
        require(locked(a.suite, rows) == doc, "existing freeze differs")
        print(len(rows), sha(ref), flush=True)
    elif a.action == "measure":
        with exclusive(a.journal.parent if a.journal else Path("reports")):
            measure(a, a.suite, rows, locked(a.suite, rows))
    else:
        check(a.suite, rows, a.output)
