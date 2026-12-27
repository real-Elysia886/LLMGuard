"""Replay actual form writes on older studies. All of these messages informed development."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts import refund_components_data as components
from scripts import refund_components_services as parts
from scripts import refund_focus_data as focus
from scripts import refund_sequence_data as sequence
from scripts import refund_sequence_services as context
from scripts import refund_token_data as tokens
from scripts import refund_token_services as edits
from scripts.qwen_base import FILES, sha
from scripts.refund_dual import DualAgent
from scripts.refund_field import outcome, run_ticket
from scripts.refund_focus_eval import path
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER, ROOT
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_span_rules import folded
from scripts.refund_supervised import SupervisedAgent, check_candidate
from scripts.refund_token_runtime import Encoding, encoder
from scripts.refund_transfer_check import runtime, unpack

STUDIES = {
    "components": (components, parts, "fourteenth", 4296),
    "token": (tokens, edits, "fifteenth", 5192),
    "sequence": (sequence, context, "sixteenth", 8424),
    "fresh": (focus, focus, "dual", 3040),
}
LIMIT = 256 * 1024**2
SOURCE = FOLDER / "past-reads.json.gz"
RESULT = FOLDER / "past-results.json.gz"


def dataset(name):
    data, inventory, arm, n = STUDIES[name]
    if name == "fresh":
        rows = focus.cases()
        ref = unpack(path("fresh", "dual"))["records"]
        prior = unpack(path("fresh"), LIMIT)["records"]
        for key, d in ref.items():
            if d["calls"] and "vector" not in d:
                d["vector"] = prior["focus/" + key]["vector"]
    else:
        rows = [r for part in data.groups().values() for r in part]
        ref = unpack(ROOT / "evidence" / name / "live.json.gz", LIMIT)["live"][arm]
    require(len(rows) == n and set(ref) == {r.key for r in rows}, "incomplete historical rows")
    return rows, inventory, ref


def readout(d):
    # Study 14 only logged a pooled vector. A new position read is required.
    if not d.get("calls") or "sequence" not in d:
        return {}
    return dict(
        sequence=d["sequence"], vector=d["vector"], evidence=d.get("position", {}).get("evidence")
    )


def collect(base, destination, *, reader=None, logs=None):
    """Keep only additional observations. The compact format also covers tokenized abstentions."""
    from tokenizers import Tokenizer

    token_file = base / "tokenizer.json"
    require(
        not destination.exists() and sha(token_file) == FILES[token_file.name][1],
        "new archive or tokenizer required",
    )
    tok = Tokenizer.from_file(str(token_file))
    require(tok.padding is tok.truncation is None, "unexpected tokenizer settings")
    payload = {}
    for number, name in enumerate(STUDIES, 14):
        rows, inventory, ref = dataset(name)
        recorded = {}
        if logs and name != "fresh":
            with gzip.open(logs / f"{number}.jsonl.gz", "rt", encoding="utf8") as f:
                raw = [json.loads(line) for line in f]
            require([k for k, _ in raw] == [r.key for r in rows], "wrong local run")
            recorded = dict(raw)
        agent = DualAgent(Origin.CUSTOMER, catalog=inventory.catalog(), book=inventory.book())
        group = {}
        for r in rows:
            t = tok.encode(r.text)
            code = Encoding.capture(r.text, t.ids, t.offsets)
            if name == "fresh":
                trial = ref[r.key]
            elif logs:
                trial = recorded[r.key]
                require(trial["reason"] != "model_failure", "interrupted run")
            else:
                trial = run_ticket(agent, r, code, reader=reader)
            item = dict(
                ids=t.ids,
                offsets=t.offsets,
                before=trial["action"],
                reason=trial["reason"],
                calls=trial["calls"],
            )
            if trial["calls"]:
                read = readout(trial)
                require(
                    digest([r.text, t.ids, t.offsets])
                    == digest([r.text, read["sequence"]["ids"], read["sequence"]["offsets"]]),
                    "changed tokens",
                )
                item["seal"] = digest(read)
                if digest(read) != digest(readout(ref[r.key])):
                    item["extra"] = read
            group[r.key] = item
        payload[name] = group
    stats = unpack(logs / "runtime.json.gz") if logs else reader.stats
    runtime(stats)
    compress(destination, dict(studies=payload, runtime=stats, tokenizer=sha(token_file)))


def restore(item, reference):
    record = {"calls": item["calls"], "tokens": 0}
    if item["calls"]:
        read = item["extra"] if "extra" in item else readout(reference)
        require(digest(read) == item["seal"], "changed historical vector")
        record.update(vector=read["vector"], sequence=read["sequence"], tokens=len(item["ids"]))
        if read["evidence"] is not None:
            record["position"] = dict(evidence=read["evidence"])
    return record


def replay(name, saved):
    rows, inventory, reference = dataset(name)
    require(list(saved) == [r.key for r in rows], "missing historical ticket")
    agents = [
        cls(Origin.CUSTOMER, catalog=inventory.catalog(), book=inventory.book(), offline=True)
        for cls in (DualAgent, SupervisedAgent)
    ]
    decisions = {}
    totals: Counter[str] = Counter()
    for r in rows:
        item = saved[r.key]
        code = Encoding.capture(r.text, item["ids"], item["offsets"])
        rec = restore(item, reference[r.key])
        prior, now = [run_ticket(a, r, code, record=rec) for a in agents]
        require(
            all(prior[k] == item[k] for k in ("calls", "reason"))
            and prior["action"] == item["before"]
            and prior.get("position_binding") == now.get("position_binding")
            and now["calls"] == prior["calls"]
            and now["tokens"] == prior["tokens"],
            "changed observation " + r.key,
        )
        candidate = prior["action"] in ("ask", "propose")
        why = check_candidate(folded(r.text), prior) if candidate else None
        require(
            now["action"] == ("review" if why else prior["action"])
            and now["reason"] == (why or prior["reason"])
            and bool(now.get("screen")) == candidate,
            "changed route " + r.key,
        )
        if name == "fresh":
            original = {k: v for k, v in reference[r.key].items() if k != "ms"}
            actual = {k: v for k, v in prior.items() if k not in ("question", "position_binding")}
            require(digest(actual) == digest(original), "dual replay " + r.key)
        decisions[r.key] = dict(
            lang=r.lang,
            gold=r.gold,
            prior=outcome(prior),
            screened=outcome(now),
            trace=digest([prior, now]),
        )
        totals["messages"] += 1
        totals["calls"] += now["calls"]
        for label, d in (("prior", prior), ("screened", now)):
            totals[label + "_correct"] += r.gold and d.get("question") == "intent"
            totals[label + "_mistakes"] += not r.gold and d.get("question") == "intent"
            totals[label + "_proposals"] += d["action"] == "propose"
            totals[label + "_wrong_proposals"] += not r.gold and d["action"] == "propose"
    require(
        not totals["screened_mistakes"]
        and not totals["screened_wrong_proposals"]
        and totals["screened_correct"] > 0,
        "historical control failure " + name,
    )
    print(name, dict(totals), flush=True)
    return dict(totals=dict(totals), decisions=decisions)


def verify_reads(path: Path = SOURCE) -> dict[str, Any]:
    src = unpack(path, LIMIT)
    runtime(src["runtime"])
    require(
        src["runtime"]["batch_threads"] == 2
        and src["runtime"]["pooling"] == "none"
        and src["tokenizer"] == FILES["tokenizer.json"][1]
        and list(src["studies"]) == list(STUDIES),
        "unexpected past studies",
    )
    return src["studies"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", type=Path, help="repeat studies 14–16 into a fresh file")
    p.add_argument("--save", type=Path, help="store verified per-message results at a new path")
    args = p.parse_args()
    if args.measure:
        require(not args.measure.exists(), "new output required")
        with encoder(args.cpu, args.base, args.server) as enc:
            collect(args.base, args.measure, reader=enc)
        require(
            digest(verify_reads(args.measure)) == digest(verify_reads()), "new observation drift"
        )
    result = {k: replay(k, group) for k, group in verify_reads().items()}
    if args.save:
        compress(args.save, result)
        require(digest(unpack(args.save)) == digest(result), "write mismatch")
    if not args.save or args.save.resolve() != RESULT.resolve():
        require(digest(unpack(RESULT)) == digest(result), "regression changed")


if __name__ == "__main__":
    main()
