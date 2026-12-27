"""Bilingual two-connection races, including a real Q8 read during a host cache refresh."""

from __future__ import annotations

import argparse
import base64
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from scripts.qwen_base import sha
from scripts.refund_casework import safeguards, simulate
from scripts.refund_components import Components
from scripts.refund_components_data import groups
from scripts.refund_components_eval import HOST, LIVE, LOCK, RACE, TRIAL, agents
from scripts.refund_components_services import book, catalog, services
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs as callbacks
from scripts.refund_dialogue_host import unexpected
from scripts.refund_dialogue_race import MODES, overlap, validate
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_data import save

CACHE = ("remove", "stale", "replaced", "conflict", "restore", "other_order")
ERRORS = (
    "empty",
    "nonfinite",
    "short",
    "detached",
    "unavailable",
    "timeout",
    "refresh_in_tokenizer",
    "withdraw_in_tokenizer",
)
OLD, NEW = LIVE


def inputs():
    data = unpack(TRIAL)
    lengths = read(LOCK)["lengths"]
    rows = {r.key: r for part in groups().values() for r in part}
    require(
        data["plan"] == sha(LOCK)
        and all(set(data["live"][a]) == set(rows) == set(lengths) for a in LIVE),
        "changed host source",
    )
    return rows, data["live"], lengths


def selection(rows, live):
    """First newly recovered form and first proposal with actual inference in each language."""
    return tuple(
        next(
            r.key
            for r in rows.values()
            if r.gold
            and r.lang == lang
            and live[NEW][r.key]["action"] == a
            and live[NEW][r.key]["calls"] == 1
            and (
                a == "propose"
                or (
                    live[OLD][r.key]["action"] == "review"
                    and live[NEW][r.key]["reason"] == "confirmed_part"
                )
            )
        )
        for a in ("ask", "propose")
        for lang in ("zh", "en")
    )


def update(cache, item, mode):
    row = item.listing()
    o = item.order
    if mode == "other_order":
        other = next(s for s in services() if s.order != o)
        cache.refresh(other.order, ())
    elif mode in ("remove", "restore"):
        cache.refresh(o, ())
        if mode == "restore":
            cache.refresh(o, (row,))
    elif mode == "stale":
        cache.refresh(o, (replace(row, revision=row.revision - 1),))
    elif mode == "replaced":
        cache.refresh(o, (replace(row, parts=(item.alias,)),))
    elif mode == "conflict":
        cache.refresh(o, (row, row))
    else:
        raise ValueError("unknown change")


def race_cache(path, r, enc, mode):
    cache = book()
    agent = Components(Origin.CUSTOMER, catalog=catalog(), book=cache)
    item = next(s for s in services() if s.order == r.order)
    before = cache.get(r.order, item.title)
    started = Event()
    ts = {}
    vectors = []

    def infer(ids):
        ts["start"] = time.perf_counter_ns()
        started.set()
        v = enc.embed(ids)
        ts["end"] = time.perf_counter_ns()
        vectors.append(base64.b64encode(PACK.pack(*v)).decode())
        return v

    with (
        CooperativeLedger(path) as db,
        CooperativeLedger(path) as reader,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        setup(db, r, "fresh")
        f = pool.submit(agent.observe, db, "A", r.message, enc.tokens, infer, ask=True)
        if not started.wait(10):
            f.result()
            raise ValueError("missing Q8 call")
        ts["begin"] = time.perf_counter_ns()
        update(cache, item, mode)
        ts["committed"] = time.perf_counter_ns()
        outcome = f.result(timeout=60)
        audit = check_audit(reader, r)
        require(audit == check_audit(db, r), "inconsistent order")
        return dict(
            ns={k: v - ts["start"] for k, v in ts.items()},
            vectors=vectors,
            before=asdict(before),
            after=asdict(cache.get(r.order, item.title)),
            outcome=outcome,
            audit=audit,
        )


def validate_cache(r, row, rec, mode):
    ns = row["ns"]
    require(
        0 == ns["start"] <= ns["begin"] < ns["committed"] < ns["end"]
        and row["vectors"] == [rec["vector"]],
        "no overlap",
    )
    cache = book()
    item = next(s for s in services() if s.order == r.order)
    before = cache.get(r.order, item.title)
    update(cache, item, mode)
    after = cache.get(r.order, item.title)
    require(
        (before == after) == (mode == "other_order")
        and (
            mode != "restore" or (after.stamp == before.stamp and after.epoch == before.epoch + 2)
        ),
        "epoch",
    )
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        expected = dict(action="discard", reason="catalog_changed", calls=1, tokens=rec["tokens"])
        if mode == "other_order":
            expected = {k: v for k, v in rec.items() if k not in ("vector", "ms")}
            if rec["action"] == "ask":
                db.ask(db.state("A").ticket, "intent")
                expected["question"] = "intent"
        witness = dict(
            ns=ns,
            vectors=[rec["vector"]],
            before=asdict(before),
            after=asdict(after),
            outcome=expected,
            audit=check_audit(db, r),
        )
        require(digest(witness) == digest(row), "cache response " + r.key + " " + mode)
    return [round(ns[k] / 1e6, 3) for k in ("committed", "end")]


def record(a):
    require(not a.path.exists(), "choose a fresh path")
    rows, live, _ = inputs()
    keys = selection(rows, live)
    agent = agents()[NEW]
    out: dict[str, dict[str, list[float]]] = {}
    with TemporaryDirectory() as tmp, encoder_for(a.cpu, a.base, a.server) as (enc, _):
        for k in keys:
            out[k] = {}
            for m in MODES + CACHE:
                path = Path(tmp) / (k + m + ".db")
                out[k][m] = (
                    overlap(path, agent, rows[k], enc, m)
                    if m in MODES
                    else race_cache(path, rows[k], enc, m)
                )
            print(k, flush=True)
    save(a.path, dict(source=sha(TRIAL), runtime=enc.stats, cases=out))


def race(path=RACE):
    doc = read(path)
    runtime(doc["runtime"])
    rows, live, _ = inputs()
    ids = selection(rows, live)
    require(
        doc["source"] == sha(TRIAL) and len(set(ids)) == 4 and set(ids) == set(doc["cases"]),
        "race selection",
    )
    result = {}
    for k in ids:
        modes = doc["cases"][k]
        require(set(modes) == set(MODES + CACHE), "missing race")
        result[k] = {
            m: (validate if m in MODES else validate_cache)(rows[k], x, live[NEW][k], m)
            for m, x in modes.items()
        }
    return result


def failed(r, rec, n, mode):
    agent = Components(Origin.CUSTOMER, catalog=catalog(), book=book())
    tokenize, _ = callbacks(r, rec, n)
    observed = []
    with CooperativeLedger() as db:
        setup(db, r, "fresh")

        def encode(text):
            ids = tokenize(text)
            if mode == "refresh_in_tokenizer":
                agent.book.refresh(r.order, ())
            if mode == "withdraw_in_tokenizer":
                db.receive("A", follow_up=True)
            return ids

        def infer(ids):
            observed.append(len(ids))
            if mode == "empty":
                return [0.0] * 1024
            if mode == "short":
                return [0.0] * 1023
            if mode == "nonfinite":
                return [float("nan")] + [0.0] * 1023
            if mode == "detached":
                return {"action": "ask"}
            if mode == "timeout":
                raise TimeoutError("encoder timeout")
            return unexpected(ids)

        d = agent.observe(
            db, "A", r.message, encode, None if mode == "unavailable" else infer, ask=True
        )
        called = mode not in ("unavailable", "refresh_in_tokenizer", "withdraw_in_tokenizer")
        reason = {
            "refresh_in_tokenizer": "catalog_changed",
            "withdraw_in_tokenizer": "order_changed",
            "unavailable": "unavailable",
        }.get(mode, "model_failure")
        require(
            observed == ([n] if called else [])
            and d["calls"] == int(called)
            and d["tokens"] == sum(observed)
            and d["action"] == ("discard" if reason.endswith("_changed") else "review")
            and d["reason"] == reason
            and db.state("A").closed == (mode == "withdraw_in_tokenizer"),
            "failure handling " + r.key + " " + mode + " " + str(d),
        )
        return dict(result=d, audit=check_audit(db, r))


def verify(path=HOST, *, write=False):
    rows, live, lengths = inputs()
    models = agents()
    config = {k: (models[k], rows, live[k], lengths) for k in LIVE}
    result = {k: simulate(config[k], TRIAL) for k in LIVE}
    result["safeguards"] = safeguards(config[NEW])
    result["failures"] = {
        k: {m: failed(rows[k], live[NEW][k], lengths[k], m) for m in ERRORS}
        for k in selection(rows, live)
    }
    if write:
        compress(path, result)
    require(digest(result) == digest(unpack(path)), "host drift")
    return dict(
        safeguards=result["safeguards"]["counts"],
        failures=len(ERRORS) * len(result["failures"]),
        **{k: result[k]["summary"] for k in LIVE},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=RACE)
    p.add_argument("--host", type=Path, default=HOST)
    p.add_argument("--only", choices=("race", "host"))
    a = p.parse_args()
    if a.measure:
        record(a)
    if a.only != "host":
        print(race(a.path), flush=True)
    if a.only != "race":
        print(verify(a.host, write=a.save))
