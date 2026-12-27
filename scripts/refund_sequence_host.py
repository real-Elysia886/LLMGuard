"""Simulate both policies, history conflicts, invalid forms, corrupt results and post-inference changes."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.refund_casework import safeguards, simulate
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_dialogue_race import MODES, change, trace
from scripts.refund_handoff import Origin
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_sequence import SequenceAgent
from scripts.refund_sequence_eval import HOST, TRIAL, agents
from scripts.refund_sequence_race import inputs, selected, update
from scripts.refund_sequence_replay import LIMIT, LIVE, NEW, body
from scripts.refund_sequence_services import book, catalog
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_host import CACHE_MODES, ERRORS, Replay, corrupt
from scripts.refund_token_replay import callbacks
from scripts.refund_transfer_check import unpack

CORRUPT = (
    "missing_head",
    "not_finite",
    "wrong_type",
    "wrong_width",
    "bad_index",
    "bad_span",
    "threshold",
    "ceiling",
    "wrong_mode",
    "tool",
    "reason",
    "wrong_vote",
    "empty",
    "timeout",
)
POST = tuple("after_" + m for m in MODES + CACHE_MODES) + tuple("write_" + m for m in MODES)


def failed(sample, mode):
    r, rec = sample.row, sample.record
    agent = sample.agent()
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
            and db.state("A").closed == (mode == "withdraw_in_tokenizer")
            and db.counts()[1] == 0,
            "failure " + r.key + " " + mode + " " + repr(d)[:190],
        )
        return dict(result=d, audit=check_audit(db, r))


def mutate(result, mode):
    if mode == "timeout":
        raise TimeoutError("readout timeout")
    if mode == "empty":
        return {}
    row = result["readouts"]["bidirectional"]
    if mode == "missing_head":
        del result["readouts"]["forward"]
    elif mode == "not_finite":
        row["score"] = float("nan")
    elif mode == "wrong_type":
        row["tags"][0] = True
    elif mode == "wrong_width":
        row["tags"].pop()
    elif mode == "bad_index":
        row["peak"] += 1
    elif mode == "bad_span":
        row["peak_span"] = [-1, 0]
    elif mode == "threshold":
        row["cut"] = -1.0
    elif mode == "ceiling":
        row["maximum"] = 1.0
    elif mode == "wrong_mode":
        result["model"] = "forward"
    elif mode == "tool":
        result["tool"] = "refund"
    elif mode == "reason":
        result["reason"] = "propose"
    elif mode == "wrong_vote":
        row["reason"] = "propose"
    elif mode == "list_readouts":
        result["readouts"] = list(result["readouts"])
    elif mode == "null_head":
        result["readouts"]["forward"] = None
    elif mode == "null_readouts":
        result["readouts"] = None
    else:
        raise ValueError("bad mode")
    return result


def corrupt_head(sample, mode):
    r, rec = sample.row, sample.record
    agent = sample.agent(True)
    evaluate = agent.model.evaluate
    with (
        CooperativeLedger() as db,
        patch.object(
            agent.model, "evaluate", side_effect=lambda *args: mutate(evaluate(*args), mode)
        ) as probe,
    ):
        setup(db, r, "fresh")
        start = db.snapshot(r.order)
        outcome = agent.observe(db, "A", r.message, *callbacks(r, rec, rec["tokens"]), ask=True)
        require(
            probe.call_count == 1
            and outcome
            == dict(action="review", reason="model_failure", calls=1, tokens=rec["tokens"])
            and start == db.snapshot(r.order)
            and db.counts() == (1, 0),
            "corrupt readout " + mode,
        )
        return dict(outcome=outcome, audit=check_audit(db, r))


def late(path, sample, at, *, refresh_inventory=update):
    """Deterministic interleavings. The later one is inside db.ask, before its SQL transaction."""
    r, rec = sample.row, sample.record
    agent = sample.agent(True)
    item = sample.item()
    point, mode = at.split("_", 1)
    hits = []
    with CooperativeLedger(path) as db, CooperativeLedger(path) as other:
        setup(db, r, "fresh")

        def inject():
            hits.append(at)
            if mode in MODES:
                change(other, r, mode)
            else:
                refresh_inventory(agent.book, item, mode)

        real_evaluate = agent.model.evaluate
        real_ask = db.ask

        def after(*args):
            value = real_evaluate(*args)
            if point == "after":
                inject()
            return value

        def write(*args):
            if point == "write":
                inject()
            return real_ask(*args)

        with (
            patch.object(agent.model, "evaluate", side_effect=after),
            patch.object(db, "ask", side_effect=write),
        ):
            d = agent.observe(db, "A", r.message, *callbacks(r, rec, rec["tokens"]), ask=True)
        require(
            hits == [at]
            and d["calls"] == 1
            and d["tokens"] == rec["tokens"]
            and db.counts()[1] == 0,
            "interleaving not reached",
        )
        with CooperativeLedger() as ref:
            setup(ref, r, "fresh")
            if mode in MODES:
                change(ref, r, mode)
            if mode in ("unrelated", "other_order"):
                ref.ask(ref.state("A").ticket, "intent")
                expected = dict(body(rec), question="intent")
            else:
                reason = "order_changed" if mode in MODES else "catalog_changed"
                expected = dict(action="discard", reason=reason, calls=1, tokens=rec["tokens"])
            audit = trace(db, r, mode)
            require(
                digest(d) == digest(expected)
                and digest(audit) == digest(trace(ref, r, mode)) == digest(trace(other, r, mode)),
                "stale result " + at + " " + r.key,
            )
        return dict(result=d, audit=audit)


def faults(samples):
    failed_reads = {}
    failed_heads = {}
    changes = {}
    with TemporaryDirectory() as root:
        for k, sample in samples.items():
            failed_reads[k] = {name: failed(sample, name) for name in ERRORS}
            if sample.group != "propose":
                failed_heads[k] = {name: corrupt_head(sample, name) for name in CORRUPT}
                changes[k] = {
                    name: late(Path(root) / (k + "-" + name + ".db"), sample, name) for name in POST
                }
    return dict(inference=failed_reads, readouts=failed_heads, interleavings=changes)


def channels(rows):
    counts = {}
    for o in Origin:
        if o is Origin.CUSTOMER:
            continue
        agent = SequenceAgent(o, catalog=catalog(), book=book())
        counts[o.value] = 0
        for r in rows.values():
            with CooperativeLedger() as db:
                setup(db, r, "fresh")
                before = db.snapshot(r.order)
                d = agent.observe(db, "A", r.message, unexpected, unexpected, ask=True)
                require(
                    d == dict(action="review", reason="unverified_channel", calls=0, tokens=0)
                    and db.snapshot(r.order) == before,
                    "indirect channel",
                )
                counts[o.value] += 1
    return counts


def simulations(rows, live, lengths, trial):
    instances = agents(offline=True)
    configs = {
        a: (Replay(instances[a], rows, live[a], lengths), rows, live[a], lengths) for a in LIVE
    }
    doc = {}
    for a in LIVE:
        doc[a] = simulate(configs[a], trial)
        print(a, doc[a]["summary"], flush=True)
    doc["safeguards"] = safeguards(configs[NEW])
    return doc


def verify(path=HOST, trial=TRIAL, *, write=False):
    rows, live, lengths = inputs(trial)
    errors = faults(selected(rows, live))
    counts = {k: sum(len(v) for v in m.values()) for k, m in errors.items()}
    print(counts, flush=True)
    result = simulations(rows, live, lengths, trial)
    result.update(errors=errors, channels=channels(rows))
    if write:
        require(not path.exists(), "fresh output required")
        compress(path, result)
    require(digest(result) == digest(unpack(path, LIMIT)), "host replay changed")
    return dict(
        faults=counts,
        channels=result["channels"],
        safeguards=result["safeguards"]["counts"],
        **{k: result[k]["summary"] for k in LIVE},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--trial", type=Path, default=TRIAL)
    p.add_argument("--host", type=Path, default=HOST)
    a = p.parse_args()
    print(verify(a.host, a.trial, write=a.save))
