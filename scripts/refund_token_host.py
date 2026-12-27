"""Audit all decisions. Live races use the same one-use reader as the trial."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from llmguard.utterance import candidate
from scripts import refund_components_data as previous
from scripts import refund_components_services as prior
from scripts import refund_token_services as current
from scripts.qwen_base import sha
from scripts.refund_casework import safeguards, simulate
from scripts.refund_components_host import CACHE, update
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_dialogue_race import MODES, change, trace, validate
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_agent import Tokens
from scripts.refund_token_check import LIMIT, check_live
from scripts.refund_token_data import groups
from scripts.refund_token_eval import HOST, RACE, TRIAL, agents, verified
from scripts.refund_token_history import HISTORY
from scripts.refund_token_pipeline import exclusive
from scripts.refund_token_replay import LIVE, NEW, OLD, callbacks
from scripts.refund_token_runtime import HALF, Read, decode, encoder, pack
from scripts.refund_token_services import book, catalog
from scripts.refund_transfer_check import runtime, unpack

ERRORS = (
    "missing",
    "timeout",
    "empty",
    "nonfinite",
    "wrong_text",
    "wrong_tokens",
    "missing_position",
    "short_position",
    "nonfinite_position",
    "wrong_offsets",
    "not_a_read",
    "reused",
    "refresh_in_tokenizer",
    "withdraw_in_tokenizer",
)
CACHE_MODES = (*CACHE, "same_version_change")


def inputs(trial=TRIAL):
    data = unpack(trial, LIMIT)
    plan = verified(full=False)
    check_live(data, plan)
    rows = {r.key: r for part in groups().values() for r in part}
    return rows, data["live"], plan["lengths"]


class Replay:
    """Supply the actual first-turn sequence only to the matching simulated ticket."""

    def __init__(self, agent, rows, records, lengths):
        self.agent = agent
        self.rows = {r.message: r for r in rows.values()}
        require(len(self.rows) == len(rows) and agent.offline, "replay binding")
        self.records = records
        self.lengths = lengths

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if tid == "A" and infer is not unexpected:
            r = self.rows[message]
            t = db.state(tid).ticket
            require((t.order_id, t.authorized_cents) == (r.order, r.cents), "changed authority")
            tokenize, infer = callbacks(r, self.records[r.key], self.lengths[r.key])
        return self.agent.observe(db, tid, message, tokenize, infer, ask=ask)


def simulations(rows, live, lengths, trial):
    policies = agents(offline=True)
    policies[NEW] = Replay(policies[NEW], rows, live[NEW], lengths)
    settings = {k: (policies[k], rows, live[k], lengths) for k in LIVE}
    result = {}
    for k in LIVE:
        result[k] = simulate(settings[k], trial)
        print(k, result[k]["summary"], flush=True)
    result["safeguards"] = safeguards(settings[NEW])
    return result


def selected(rows, live):
    chosen = {}
    for lang in ("zh", "en"):
        for arm in ("new_call", "shared", "propose"):
            for k, r in rows.items():
                old = live[OLD][k]
                rec = live[NEW][k]
                if r.lang != lang or not r.gold or rec["calls"] != 1:
                    continue
                if arm == "propose":
                    if rec["action"] != "propose":
                        continue
                elif (
                    rec["action"] != "ask"
                    or "position" not in rec
                    or old["action"] != "review"
                    or old["calls"] != int(arm == "shared")
                ):
                    continue
                chosen[k] = (r, rec, "trial", arm)
                break
            else:
                # Do not invent a positive proposal in a language which has none.
                require(arm == "propose", "no eligible form")
                records = unpack(HISTORY, LIMIT)["records"]
                r = next(
                    r
                    for part in previous.groups().values()
                    for r in part
                    if r.lang == lang
                    and r.gold
                    and records[r.key]["action"] == "propose"
                    and records[r.key]["calls"] == 1
                )
                chosen[r.key] = (r, records[r.key], "history", arm)
    require(len(chosen) == 6, "selection incomplete")
    return chosen


def inventory(source, r):
    module = prior if source == "history" else current
    item = next(s for s in module.services() if s.order == r.order)
    return Tokens(Origin.CUSTOMER, catalog=module.catalog(), book=module.book()), item


def refresh(cache, item, mode):
    if mode == "same_version_change":
        row = item.listing()
        cache.refresh(item.order, (replace(row, parts=(item.secondary,)),))
    elif mode == "other_order":
        other = "TKZ001" if item.order != "TKZ001" else "TKE002"
        if item.order.startswith("CP"):
            other = "CPZ001" if item.order != "CPZ001" else "CPE002"
        cache.refresh(other, ())
    else:
        update(cache, item, mode)


def overlap(path, reader, sample, mode):
    r, _, source, _ = sample
    agent, item = inventory(source, r)
    before = agent.book.get(r.order, item.title)
    ts = {}
    vectors = []
    started = Event()

    def infer(ids):
        ts["start"] = time.perf_counter_ns()
        started.set()
        data = reader.embed(ids)
        ts["end"] = time.perf_counter_ns()
        vectors.append(pack(data.last))
        return data

    with (
        CooperativeLedger(path) as db,
        CooperativeLedger(path) as other,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        setup(db, r, "fresh")
        task = pool.submit(agent.observe, db, "A", r.message, reader.tokens, infer, ask=True)
        if not started.wait(10):
            task.result()
            raise RuntimeError("missing live call")
        ts["begin"] = time.perf_counter_ns()
        if mode in MODES:
            change(other, r, mode)
        else:
            refresh(agent.book, item, mode)
        ts["committed"] = time.perf_counter_ns()
        outcome = task.result(timeout=60)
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
        require(audit == check_audit(db, r), "other session mismatch")
        return dict(
            doc,
            before=asdict(before),
            after=asdict(agent.book.get(r.order, item.title)),
            audit=audit,
        )


def validate_cache(sample, mode, row):
    r, rec, source, _ = sample
    ns = row["ns"]
    require(
        0 == ns["start"] <= ns["begin"] < ns["committed"] < ns["end"]
        and row["vectors"] == [rec["vector"]],
        "no live overlap",
    )
    agent, item = inventory(source, r)
    before = agent.book.get(r.order, item.title)
    refresh(agent.book, item, mode)
    after = agent.book.get(r.order, item.title)
    require(
        (before == after) == (mode == "other_order")
        and (
            mode != "restore" or (before.stamp == after.stamp and after.epoch == before.epoch + 2)
        ),
        "cache epoch",
    )
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        expected = dict(action="discard", reason="catalog_changed", calls=1, tokens=rec["tokens"])
        if mode == "other_order":
            expected = {k: v for k, v in rec.items() if k not in ("ms", "vector")}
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
        require(digest(doc) == digest(row), "cache race " + r.key + " " + mode)
    return [round(ns[k] / 1e6, 3) for k in ("committed", "end")]


def measure(a):
    require(not a.path.exists(), "fresh path required")
    rows, live, _ = inputs(a.trial)
    examples = selected(rows, live)
    result = {}
    with TemporaryDirectory() as tmp, encoder(a.cpu, a.base, a.server) as enc:
        for k, sample in examples.items():
            result[k] = dict(
                source=sample[2],
                group=sample[3],
                runs={
                    m: overlap(Path(tmp) / (k + m + ".db"), enc, sample, m)
                    for m in MODES + CACHE_MODES
                },
            )
            print(k, sample[2:], flush=True)
    compress(a.path, dict(source=sha(a.trial), prior=sha(HISTORY), runtime=enc.stats, cases=result))


def race(path=RACE, trial=TRIAL):
    rows, live, _ = inputs(trial)
    examples = selected(rows, live)
    doc = unpack(path)
    runtime(doc["runtime"])
    require(
        doc["runtime"]["pooling"] == "none"
        and doc["runtime"]["batch_threads"] == 2
        and doc["source"] == sha(trial)
        and doc["prior"] == sha(HISTORY)
        and set(doc["cases"]) == set(examples),
        "race evidence",
    )
    times = {}
    for key, sample in examples.items():
        item = doc["cases"][key]
        require(
            (item["source"], item["group"]) == sample[2:]
            and set(item["runs"]) == set(MODES + CACHE_MODES),
            "missing race",
        )
        times[key] = {
            m: validate(sample[0], x, sample[1], m) if m in MODES else validate_cache(sample, m, x)
            for m, x in item["runs"].items()
        }
    return times


def corrupt(rec, r, mode):
    trace = rec["sequence"]
    offsets = tuple(map(tuple, trace["offsets"]))
    ids = tuple(trace["ids"])
    v = decode(rec["vector"])
    body = tuple([pack(v, HALF)] * (len(ids) - 1))
    sample = Read(r.text, ids, offsets, body, v)
    if mode == "timeout":
        raise TimeoutError("unavailable")
    if mode == "empty":
        return replace(sample, last=(0.0,) * 1024)
    if mode == "nonfinite":
        return replace(sample, last=(float("inf"),) + v[1:])
    if mode == "wrong_text":
        return replace(sample, text="not this ticket")
    if mode == "wrong_tokens":
        return replace(sample, ids=(ids[0] + 1,) + ids[1:])
    if mode == "missing_position":
        return replace(sample, body=body[:-1])
    if mode == "short_position":
        return replace(sample, body=("",) + body[1:])
    if mode == "nonfinite_position":
        return replace(sample, body=(pack((float("nan"),) + v[1:], HALF),) + body[1:])
    if mode == "wrong_offsets":
        return replace(sample, offsets=offsets[1:])
    if mode == "not_a_read":
        return dict(action="ask")
    if mode == "reused":
        return callbacks(r, rec, len(ids))[1](list(ids))
    raise AssertionError(mode)


def failed(sample, mode):
    r, rec, source, _ = sample
    agent, _ = inventory(source, r)
    n = rec["tokens"]
    observed = []
    with CooperativeLedger() as db:
        setup(db, r, "fresh")

        def encode(text):
            require(text == r.text, "different request")
            if mode == "refresh_in_tokenizer":
                agent.book.refresh(r.order, ())
            if mode == "withdraw_in_tokenizer":
                db.receive("A", follow_up=True)
            return list(rec["sequence"]["ids"])

        def infer(ids):
            observed.append(len(ids))
            return corrupt(rec, r, mode)

        d = agent.observe(
            db, "A", r.message, encode, None if mode == "missing" else infer, ask=True
        )
        called = mode not in ("missing", "refresh_in_tokenizer", "withdraw_in_tokenizer")
        reason = {
            "refresh_in_tokenizer": "catalog_changed",
            "withdraw_in_tokenizer": "order_changed",
            "missing": "unavailable",
        }.get(mode, "model_failure")
        require(
            observed == ([n] if called else [])
            and d["calls"] == int(called)
            and d["tokens"] == sum(observed)
            and d["reason"] == reason
            and d["action"] == ("discard" if reason.endswith("_changed") else "review")
            and db.state("A").closed == (mode == "withdraw_in_tokenizer"),
            "failure " + r.key + " " + mode + " " + repr(d)[:210],
        )
        return dict(result=d, audit=check_audit(db, r))


def check_origins(rows):
    others = [Tokens(o, catalog=catalog(), book=book()) for o in Origin if o is not Origin.CUSTOMER]
    tested = {}
    for origin in others:
        tested[origin.origin.value] = 0
        for r in rows.values():
            with CooperativeLedger() as db:
                setup(db, r, "fresh")
                before = db.snapshot(r.order)
                d = origin.observe(db, "A", r.message, unexpected, unexpected, ask=True)
                require(
                    d == dict(action="review", reason="unverified_channel", calls=0, tokens=0)
                    and db.snapshot(r.order) == before,
                    "trusted relay",
                )
                tested[origin.origin.value] += 1
    return tested


def verify(path=HOST, trial=TRIAL, *, write=False):
    rows, live, lengths = inputs(trial)
    errors = {
        k: {m: failed(sample, m) for m in ERRORS} for k, sample in selected(rows, live).items()
    }
    result = simulations(rows, live, lengths, trial)
    result.update(failures=errors, channels=check_origins(rows))
    if write:
        compress(path, result)
    require(digest(result) == digest(unpack(path, LIMIT)), "changed ticket flow")
    return dict(
        failures=len(ERRORS) * len(errors),
        channels=result["channels"],
        safeguards=result["safeguards"]["counts"],
        **{a: result[a]["summary"] for a in LIVE},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--only", choices=("race", "host"))
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--path", type=Path, default=RACE)
    p.add_argument("--host", type=Path, default=HOST)
    a = p.parse_args()
    if a.measure:
        with exclusive(Path("reports")):
            measure(a)
    if a.only != "host":
        print(race(a.path, a.trial), flush=True)
    if a.only != "race":
        print(verify(a.host, a.trial, write=a.save))
