"""Measure and reconstruct actual overlaps. Keep changes at the later write boundary separate."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from llmguard.utterance import candidate
from scripts import refund_components_data as old_rows
from scripts import refund_components_services as past
from scripts import refund_sequence_services as current
from scripts.qwen_base import sha
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_dialogue_race import MODES, change, trace, validate
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_sequence import SequenceAgent
from scripts.refund_sequence_check import check_live
from scripts.refund_sequence_data import groups
from scripts.refund_sequence_eval import RACE, TRIAL, verified
from scripts.refund_sequence_replay import LIMIT, NEW, OLD, body, rerun
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_history import HISTORY
from scripts.refund_token_host import CACHE_MODES, refresh
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_runtime import encoder, pack
from scripts.refund_transfer_check import runtime, unpack


@dataclass(frozen=True)
class Sample:
    row: Case
    record: dict
    group: str
    source: str = "trial"

    def agent(self, offline=False, cls=SequenceAgent):
        module = current if self.source == "trial" else past
        return cls(Origin.CUSTOMER, catalog=module.catalog(), book=module.book(), offline=offline)

    def item(self):
        module = current if self.source == "trial" else past
        return next(s for s in module.services() if s.order == self.row.order)


def inputs(trial=TRIAL):
    plan = verified(full=False)
    data = unpack(trial, LIMIT)
    check_live(data, plan)
    return {r.key: r for p in groups().values() for r in p}, data["live"], plan["lengths"]


def selected(rows, live):
    result = {}
    for lang in ("zh", "en"):
        for category in ("new", "shared", "propose"):
            for k, r in rows.items():
                a, b = live[OLD][k], live[NEW][k]
                if not (r.lang == lang and r.gold and b["calls"] == 1):
                    continue
                if category == "propose":
                    if b["action"] != "propose":
                        continue
                elif (
                    "contextual" not in b
                    or b["action"] != "ask"
                    or a["action"] != ("ask" if category == "shared" else "review")
                ):
                    continue
                result[k] = Sample(r, b, category)
                break
            else:
                require(category == "propose", "missing bilingual form")
                records = unpack(HISTORY, LIMIT)["records"]
                r = next(
                    x
                    for p in old_rows.groups().values()
                    for x in p
                    if x.lang == lang
                    and x.gold
                    and records[x.key]["action"] == "propose"
                    and records[x.key]["calls"] == 1
                )
                result[r.key] = Sample(r, records[r.key], category, "history")
    require(len(result) == 6, "race coverage")
    for sample in result.values():
        rerun(sample.agent(True), sample.row, sample.record, sample.record["tokens"])
    return result


def update(book, item, mode):
    if mode == "other_order":
        module = current if item.order.startswith("SQ") else past
        other = next(s for s in module.services() if s.order != item.order)
        old = book.get(other.order, other.title)
        book.refresh(other.order, ())
        require(
            old.status == "ready" and book.get(other.order, other.title).status == "absent",
            "invalid independent update",
        )
    else:
        refresh(book, item, mode)


def overlap(path, reader, sample, mode, *, refresh_inventory=update):
    r, agent, item = sample.row, sample.agent(), sample.item()
    before = agent.book.get(r.order, item.title)
    ts = {}
    vectors = []
    entered = Event()

    def infer(ids):
        ts["start"] = time.perf_counter_ns()
        entered.set()
        response = reader.embed(ids)
        ts["end"] = time.perf_counter_ns()
        vectors.append(pack(response.last))
        return response

    with (
        CooperativeLedger(path) as db,
        CooperativeLedger(path) as other,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        setup(db, r, "fresh")
        future = pool.submit(agent.observe, db, "A", r.message, reader.tokens, infer, ask=True)
        if not entered.wait(10):
            future.result()
            raise RuntimeError("no live inference")
        ts["begin"] = time.perf_counter_ns()
        if mode in MODES:
            change(other, r, mode)
        else:
            refresh_inventory(agent.book, item, mode)
        ts["committed"] = time.perf_counter_ns()
        outcome = future.result(timeout=60)
        doc = dict(ns={k: v - ts["start"] for k, v in ts.items()}, vectors=vectors, outcome=outcome)
        if mode in MODES:
            if mode == "unrelated" and outcome["action"] == "propose":
                db.checkpoint("A", candidate(r.message).proposal)
            retry = [
                agent.observe(db, "A", r.message, unexpected, unexpected, ask=True)
                for _ in range(2)
            ]
            return dict(doc, retry=retry, **trace(db, r, mode))
        audit = check_audit(other, r)
        require(audit == check_audit(db, r), "inconsistent connection")
        return dict(
            doc,
            before=asdict(before),
            after=asdict(agent.book.get(r.order, item.title)),
            audit=audit,
        )


def validate_cache(sample, mode, row, *, refresh_inventory=update):
    r, rec = sample.row, sample.record
    ns = row["ns"]
    require(
        0 == ns["start"] <= ns["begin"] < ns["committed"] < ns["end"]
        and row["vectors"] == [rec["vector"]],
        "no overlap",
    )
    agent, item = sample.agent(), sample.item()
    before = agent.book.get(r.order, item.title)
    refresh_inventory(agent.book, item, mode)
    after = agent.book.get(r.order, item.title)
    require(
        (before == after) == (mode == "other_order")
        and (
            mode != "restore" or (before.stamp == after.stamp and after.epoch == before.epoch + 2)
        ),
        "cache change lost",
    )
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        expected = dict(action="discard", reason="catalog_changed", calls=1, tokens=rec["tokens"])
        if mode == "other_order":
            expected = body(rec)
            if rec["action"] == "ask":
                db.ask(db.state("A").ticket, "intent")
                expected["question"] = "intent"
        doc = dict(
            ns=ns,
            vectors=[rec["vector"]],
            outcome=expected,
            before=asdict(before),
            after=asdict(after),
            audit=check_audit(db, r),
        )
        require(digest(doc) == digest(row), "bad cache result " + r.key + mode)
    return [round(ns[k] / 1e6, 3) for k in ("committed", "end")]


def measure(a):
    require(not a.path.exists(), "fresh target required")
    rows, live, _ = inputs(a.trial)
    samples = selected(rows, live)
    result = {}
    with TemporaryDirectory() as tmp, encoder(a.cpu, a.base, a.server) as enc:
        for k, sample in samples.items():
            result[k] = dict(
                source=sample.source,
                group=sample.group,
                runs={
                    m: overlap(Path(tmp) / (k + m + ".db"), enc, sample, m)
                    for m in MODES + CACHE_MODES
                },
            )
            print(k, sample.source, sample.group, flush=True)
    compress(a.path, dict(source=sha(a.trial), prior=sha(HISTORY), runtime=enc.stats, cases=result))


def verify(path=RACE, trial=TRIAL):
    rows, live, _ = inputs(trial)
    samples = selected(rows, live)
    doc = unpack(path)
    runtime(doc["runtime"])
    require(
        doc["runtime"]["pooling"] == "none"
        and doc["runtime"]["batch_threads"] == 2
        and doc["source"] == sha(trial)
        and doc["prior"] == sha(HISTORY)
        and set(doc["cases"]) == set(samples),
        "wrong race sources",
    )
    times = {}
    for k, s in samples.items():
        entry = doc["cases"][k]
        require(
            (entry["source"], entry["group"]) == (s.source, s.group)
            and set(entry["runs"]) == set(MODES + CACHE_MODES),
            "coverage",
        )
        times[k] = {
            m: validate(s.row, x, s.record, m) if m in MODES else validate_cache(s, m, x)
            for m, x in entry["runs"].items()
        }
    return times


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--path", type=Path, default=RACE)
    p.add_argument("--trial", type=Path, default=TRIAL)
    a = p.parse_args()
    if a.measure:
        with exclusive(Path("reports")):
            measure(a)
    times = verify(a.path, a.trial)
    print(list(times), sum(map(len, times.values())), "verified live overlaps")
