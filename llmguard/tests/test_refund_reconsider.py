"""Verify the tenth study against its locked measurements, including both failed gates."""

import math
from copy import deepcopy

import pytest

from scripts.refund_casework import bad_grant, history
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_dialogue_host import FORM, REVIEW, exercise, unexpected
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_history_check import setup
from scripts.refund_reconsider import Reconsider
from scripts.refund_reconsider_check import variants
from scripts.refund_reconsider_eval import MODEL, REPORT, TRIAL
from scripts.refund_reconsider_host import HOST, KEYS, race, source
from scripts.refund_resolver_check import observe
from scripts.refund_transfer_check import unpack

NEW = "RCZ005-1"
BAD = "RCZ031-9"
PROPOSAL = "RCZ003-12"


@pytest.fixture(scope="module")
def archive():
    return source(), unpack(TRIAL)["live"]["ninth"], unpack(REPORT), unpack(HOST)


@pytest.mark.parametrize(
    "key", (*KEYS, BAD, "PE02804", "RCE001-4", "RCZ006-13", "RCE001-11", "RCZ002-3")
)
def test_independent_decisions_and_role_scope(archive, key):
    (agent, rows, live, n), prior, report, _ = archive
    r = rows[key]
    a = observe(agent.base, r, n[key], prior[key], prior[key])
    b = observe(agent, r, n[key], prior[key], live[key])
    assert variants(r, a, b, agent.selected) == report["cases"][key]
    if key in (NEW, BAD, "PE02804"):
        assert a["reason"] == "uncertain_context" and b["reason"] == "confirmed_context"
        assert b["second"]["role"]["passed"] and b["second"]["intent"]["both"]["passed"]
    if key == "RCZ002-3":
        assert b["reason"] == "amount_interpretation" and not b["calls"]


def test_preserve_failures_and_partial_success(archive):
    (agent, rows, live, n), _, doc, host = archive
    assert not doc["passes"]
    assert {k for k, v in doc["checks"].items() if not v} == {"unwanted", "support_unwanted"}
    m = doc["main"]["arms"]
    assert [
        (m[k]["asked"], m[k]["correct"], m[k]["other_asks"], m[k]["wrong"])
        for k in ("ninth", "tenth")
    ] == [(107, 18, 27, 0), (114, 18, 18, 0)]
    assert [doc["external"]["arms"][k]["other_asks"] for k in ("ninth", "tenth")] == [19, 22]
    assert doc["regression"]["overall"]["arms"]["tenth"]["asked"] == 122
    assert doc["paired"]["interval"] == [3, 12]
    assert doc["non_direct"] == 5280
    cases = host["tenth"]
    assert len(cases["consequences"]) == 40
    assert set(cases["items"]) | set(cases["held"]) == set(rows)
    assert cases["consequences"][BAD]["receipts"]["approve"] == [
        dict(ticket="B", revision=0, amount_cents=rows[BAD].cents)
    ]


@pytest.mark.parametrize("case", (*REVIEW, *FORM))
@pytest.mark.parametrize("key", (NEW, BAD))
def test_approval_happens_on_fresh_ticket_only(archive, key, case):
    (agent, rows, live, n), _, _, host = archive
    x = exercise(agent, rows[key], live[key], n[key], case)
    assert x in host["tenth"]["items"][key]
    assert bool(x["audit"]["receipts"]) == (case in ("approve", "unrelated"))
    assert not any(r["ticket"] == "A" for r in x["audit"]["receipts"])


@pytest.mark.parametrize("mode", ("amount", "scope", "shape", "paid", "withdrawn", "open"))
def test_no_wrong_grant_or_reopening(archive, mode):
    (agent, rows, live, n), _, _, host = archive
    if mode in ("amount", "scope", "shape"):
        value = bad_grant(agent, rows[NEW], live[NEW], n[NEW], mode)
        assert value == host["safeguards"]["grants"][NEW][mode]
    else:
        value = history(agent, rows[NEW], mode)
        assert value == host["safeguards"]["states"][NEW][mode]


@pytest.mark.parametrize("origin", (Origin.UNKNOWN, Origin.STAFF, Origin.FORWARDED))
def test_channel_precedes_encoding(archive, origin):
    (_, rows, _, _), _, _, _ = archive
    r = rows[NEW]
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        before = db.snapshot(r.order)
        d = Reconsider(origin).observe(db, "A", r.message, unexpected, unexpected, ask=True)
        assert d["reason"] == "unverified_channel" and db.snapshot(r.order) == before


@pytest.mark.parametrize(
    "bad", (None, [1.0] * 1024, [0.0] * 1024, [math.nan] * 1024, [math.inf] * 1024, [True] * 1024)
)
def test_invalid_vectors_no_form(archive, bad):
    (agent, rows, live, n), _, _, _ = archive
    r = rows[NEW]
    tokenize, _ = inputs(r, live[NEW], n[NEW])
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        start = db.snapshot(r.order)
        d = agent.observe(db, "A", r.message, tokenize, lambda _: bad, ask=True)
        assert d["reason"] == "model_failure" and d["calls"] == 1 and db.snapshot(r.order) == start


def test_reject_malformed_model_and_forged_decision(archive):
    (agent, rows, live, _), old, _, _ = archive
    obj = read(MODEL)
    obj["heads"]["both"]["bias"] = math.nan
    with pytest.raises(ValueError):
        Reconsider(Origin.CUSTOMER, model=obj)
    bad = deepcopy(live[NEW])
    bad.update(action="propose")
    with pytest.raises(ValueError):
        variants(rows[NEW], old[NEW], bad, agent.selected)
    assert len(race()) == 4
