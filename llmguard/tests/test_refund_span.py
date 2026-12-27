"""A cooperating observer can request a fresh restatement, never create a receipt."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from llmguard.guard import Order, Ticket
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_dialogue_host import unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_span import Spans
from scripts.refund_span_check import EXTRA, NEW, OLD, check_live, matched, span_evidence, variants
from scripts.refund_span_collect import prefix
from scripts.refund_span_data import KINDS, NATURAL, catalog, groups
from scripts.refund_span_eval import ARMS, HOST, LOCK, REPORT, TRIAL
from scripts.refund_span_host import race
from scripts.refund_span_rules import partition
from scripts.refund_transfer_check import unpack


@pytest.fixture(scope="module")
def data():
    parts = groups()
    return SimpleNamespace(
        parts=parts,
        rows={r.key: r for rows in parts.values() for r in rows},
        live=unpack(TRIAL)["live"],
        doc=unpack(REPORT),
        plan=read(LOCK),
        model=Spans(Origin.CUSTOMER, catalog=catalog()),
    )


def test_resume_bound_order(tmp_path):
    path = tmp_path / "journal"
    assert prefix(path, "plan", ["k"]) == (0, 0)
    partial = dict(plan="plan", key="k", run="1", interrupted={"action": "review"})
    complete = dict(plan="plan", key="k", run="1", record={"action": "ask"})

    def write(*rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    write(partial, partial, complete)
    assert prefix(path, "plan", ["k", "m"]) == (1, 1)
    for rows in (
        (complete, complete),
        (dict(complete, key="x"),),
        (dict(complete, plan="other"),),
        (dict(complete, record=None),),
    ):
        write(*rows)
        with pytest.raises(ValueError):
            prefix(path, "plan", ["k", "m"])


def test_plan_and_interruption_coverage(data):
    d = unpack(TRIAL)
    assert set(data.rows) == set(data.plan["lengths"]) == set(data.doc["cases"])
    assert sum(len(data.parts[k]) for k in KINDS) == 2304
    assert sum(len(data.parts[k]) for k in NATURAL) == 288
    assert sum(len(data.parts[k]) for k in EXTRA) == 2572
    assert len(d["interruptions"]) >= 2
    check_live(d, data.plan)
    for change in (dict(sequence="x"), dict(runs={}), dict(live={}), dict(plan="other")):
        with pytest.raises(ValueError):
            check_live(dict(d, **change), data.plan)
    d["interruptions"][0]["interrupted"]["action"] = "ask"
    with pytest.raises(ValueError):
        check_live(d, data.plan)


def test_matched_and_language_and_complete_proposals(data):
    doc = data.doc
    assert matched(data.parts, doc["cases"]) == doc["matched"]
    assert doc["matched"]["all"][NEW]["n"] == 288
    assert set(doc["main"]["arms"]) == set(ARMS)
    for lang, n in (("zh", 20), ("en", 12)):
        v = doc["natural"][lang]["arms"]
        assert (v[OLD]["asked"], v[NEW]["asked"]) == (0, n)
    for k, arms in doc["cases"].items():
        assert (arms[OLD]["action"] == "propose") == (arms[NEW]["action"] == "propose")
        if arms[OLD]["action"] in ("discard", "stop"):
            assert arms[OLD] == arms[NEW]
        if arms[NEW]["action"] == "ask" and arms[OLD]["action"] != "ask":
            assert arms[OLD]["action"] == "review" and arms[NEW]["calls"] == 1
            assert data.live[NEW][k]["span"]["decision"]["passed"]
    assert all(not v["added"] for v in doc["regression"].values())
    assert len(doc["regression"][OLD]["fixed"]) == 3
    assert not doc["passes"] and not doc["checks"]["unwanted"]
    assert doc["main"]["failures"][NEW] == ["SPZ001-11", "SPZ025-11"]
    assert {"UNZ0118-0", "UNZ0118-1"} <= set(doc["external"]["failures"][NEW])
    assert doc["main"]["arms"][NEW]["wrong"] == doc["external"]["arms"][NEW]["wrong"] == 0


@pytest.mark.parametrize(
    "k", ["SPZ001-0", "SPE017-0", "SPZ002-6", "SPZ001-7", "SPE022-3", "UNZ0118-0"]
)
def test_offsets_and_changed_scores(data, k):
    r = data.rows[k]
    item = catalog().find(r.order)
    old = data.live[OLD][k]
    obs = deepcopy(data.live[NEW][k])
    note, focus = partition(r.message, item)
    span_evidence(r, item, note, focus)
    note["segments"][0]["start"] += 1
    with pytest.raises(ValueError):
        span_evidence(r, item, note, focus)
    obs["span"]["scores"]["paired"]["score"] += 1.0
    with pytest.raises(ValueError, match="evidence"):
        variants(r, old, obs, obs, data.model, item)


@pytest.mark.parametrize("key", ["SPZ001-0", "SPE017-0", "SPZ002-5", "SPE015-5"])
@pytest.mark.parametrize(
    "what", ["timeout", "invalid", "withdraw", "other", "unavailable", "empty"]
)
def test_stale_or_bad_read_cannot_initiate(data, key, what):
    r = data.rows[key]
    with CooperativeLedger() as db:
        db.register(Ticket("A", r.order, r.cents), Order(r.order, 10000))
        db.receive("A")
        start = db.snapshot(r.order)
        seen = []
        encode, inference = inputs(r, data.live[NEW][key], data.plan["lengths"][key])

        def observe(ids):
            seen.append(1)
            if what == "timeout":
                raise RuntimeError("interrupted encoder")
            if what == "invalid":
                return [float("nan")] * 1024
            if what == "withdraw":
                db.receive("A", follow_up=True)
            if what == "other":
                db.register(Ticket("B", r.order, r.cents))
                db.receive("B")
            return inference(ids)

        d = data.model.observe(
            db,
            "A",
            r.message,
            encode if what != "empty" else lambda _: [],
            observe if what != "unavailable" else None,
            ask=True,
        )
        assert d["action"] in ("review", "discard", "stop") and "question" not in d
        assert len(seen) == d["calls"] <= 1 and db.counts()[1] == 0
        if what in ("withdraw", "other"):
            assert d["reason"] == "order_changed" and len(seen) == 1
            again = data.model.observe(db, "A", r.message, unexpected, unexpected, ask=True)
            assert again["action"] in ("discard", "review") and not again["calls"]
        else:
            assert db.snapshot(r.order) == start


def test_actual_two_connection_timings():
    result = race()
    assert len(result) == 4 and sum(map(len, result.values())) == 20


def test_consequences_and_unbound_messages(data):
    h = unpack(HOST)
    for arm in (OLD, NEW):
        report = h[arm]
        assert set(report["items"]) | set(report["held"]) == set(data.rows)
        assert all(r.key in report["held"] for r in data.parts["bitext_original"])
        assert set(report["errors"]) == set(
            data.doc["main"]["failures"][arm] + data.doc["external"]["failures"][arm]
        )
        for k in report["errors"]:
            flows = {x["case"]: x for x in report["items"][k]}
            assert all(
                not f["audit"]["receipts"]
                for name, f in flows.items()
                if name not in ("approve", "unrelated")
            )
            assert flows["approve"]["audit"]["receipts"] == [
                dict(ticket="B", revision=0, amount_cents=data.rows[k].cents)
            ]
