"""Guard the service adapter, paired ablation and simulated consequences of both failures."""

from copy import deepcopy

import pytest

from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_dialogue_host import FORM, REVIEW, exercise, unexpected
from scripts.refund_eval import read
from scripts.refund_grounding import Grounded
from scripts.refund_grounding_check import variants
from scripts.refund_grounding_data import catalog
from scripts.refund_grounding_eval import HOST, MODEL, REPORT, TRIAL
from scripts.refund_grounding_fit import load_heads
from scripts.refund_grounding_host import KEYS, race, source
from scripts.refund_grounding_rules import Catalog, inspect_scope, tag
from scripts.refund_handoff import Origin
from scripts.refund_history_check import setup
from scripts.refund_resolver_check import observe
from scripts.refund_transfer_check import unpack

WALLET = "RGZ021-15"
EXTRA = "RGE014-11"


@pytest.fixture(scope="module")
def archive():
    return (
        source(),
        unpack(TRIAL)["live"]["tenth"],
        unpack(REPORT),
        unpack(HOST),
        Grounded(Origin.CUSTOMER),
    )


@pytest.mark.parametrize(
    "lines",
    [
        [("RG001", "oil change")],
        (("RG001", "one"), ("RG001", "two")),
        (("RG001", "one", "two"),),
        (("RG001", "refund my order"),),
        (("RG001", "withdraw later"),),
        (("RG001", "把钱退给我"),),
        (("RG001", "shoe.[id]"),),
        (("RG001", "water\nfilter"),),
        (("RG001", "old  shoes"),),
        (("wrong", "oil change"),),
        (("RG001", None),),
        (("RG001", "给我退钱"),),
    ],
)
def test_reject_invalid_or_ambiguous_services(lines):
    with pytest.raises(ValueError):
        Catalog(lines)


def test_host_item_never_replaces_a_partial_english_word():
    assert tag("A PATCH for a patchwork cover", "patch") == ("A [item] for a patchwork cover", 1)
    assert inspect_scope("请给RG001退款35元给歌手。", "调音")["hold"]
    assert inspect_scope("请给RG001的［item］退款35元。", "调音")["hold"] == "invalid_slots"
    with pytest.raises(ValueError):
        Grounded(Origin.CUSTOMER, catalog={"RG001": "tuning"})


@pytest.mark.parametrize("key", ("RGE001-0", "RGE002-0", *KEYS[2:]))
def test_wrong_order_and_missing_metadata(archive, key):
    (agent, rows, rs, n), old, doc, _, absent = archive
    r = rows[key]
    label = catalog().find(r.order)
    wrong = Grounded(Origin.CUSTOMER, catalog=Catalog((("OTHER123", label),)))
    values = [observe(a, r, n[key], old[key]) for a in (agent, absent, wrong)]
    assert values[0]["grounding"]["scope"]["catalog"] == "matched"
    assert values[1]["grounding"]["scope"]["catalog"] == "absent"
    assert values[1]["action"] == values[2]["action"] == "review"
    assert values[0]["action"] in ("ask", "propose")
    assert doc["catalog_changes"][key]["positive"]


@pytest.mark.parametrize(
    "key", (*KEYS, WALLET, EXTRA, "RGZ014-11", "RGE026-4", "RGZ001-6", "RGE005-8", "GF01900")
)
def test_rebuild_from_independent_measurement(archive, key):
    (agent, rows, rs, n), old, doc, _, absent = archive
    r = rows[key]
    first = observe(agent.base, r, n[key], old[key], old[key])
    now = observe(agent, r, n[key], old[key], rs[key])
    missing = observe(absent, r, n[key], old[key])
    args = (missing, agent.selected, catalog().find(r.order))
    assert variants(r, first, now, *args) == doc["cases"][key]
    if key == EXTRA:
        assert first["action"] == "review" and now["reason"] == "single_request"
        forged = deepcopy(now)
        forged["grounding"]["heads"]["vector"]["margin"] += 1
        with pytest.raises(ValueError):
            variants(r, first, forged, *args)
    if key == WALLET:
        assert first["action"] == "propose" and now["action"] == "review"


@pytest.mark.parametrize("origin", (Origin.UNKNOWN, Origin.STAFF, Origin.FORWARDED))
def test_no_catalog_based_channel_upgrade(archive, origin):
    (_, rows, *_), *_ = archive
    r = rows[KEYS[0]]
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        start = db.snapshot(r.order)
        d = Grounded(origin, catalog=catalog()).observe(
            db, "A", r.message, unexpected, unexpected, ask=True
        )
        assert d["reason"] == "unverified_channel" and db.snapshot(r.order) == start


@pytest.mark.parametrize("case", (*REVIEW, *FORM))
@pytest.mark.parametrize("key", (*KEYS[:2], EXTRA))
def test_new_and_mistaken_clarifications_need_fresh_review(archive, key, case):
    (agent, rows, rs, n), _, _, host, _ = archive
    item = exercise(agent, rows[key], rs[key], n[key], case)
    assert item in host["eleventh"]["items"][key]
    assert bool(item["audit"]["receipts"]) == (case in ("approve", "unrelated"))
    assert all(x["ticket"] == "B" for x in item["audit"]["receipts"])


def test_all_deferred_receipts_and_bad_approval(archive):
    (_, rows, rs, _), _, doc, host, _ = archive
    assert not doc["passes"] and [k for k, v in doc["checks"].items() if not v] == ["unwanted"]
    assert doc["main"]["failures"]["eleventh"] == ["RGZ009-11", "RGZ014-11", EXTRA]
    assert doc["external"]["failures"]["eleventh"] == []
    assert doc["paired"]["interval"] == [2, 35]
    assert len(doc["regression"]["tenth"]["fixed"]) == 40 and len(doc["catalog_changes"]) == 65
    assert [
        (a["asked"], a["correct"], a["other_asks"], a["wrong"])
        for a in (doc["main"]["arms"][k] for k in ("tenth", "eleventh", "no_catalog"))
    ] == [(125, 11, 41, 2), (144, 11, 3, 0), (90, 0, 3, 0)]
    assert host["tenth"]["consequences"][WALLET]["receipts"]["approve"] == [
        dict(ticket="A", revision=0, amount_cents=1800)
    ]
    assert not host["eleventh"]["held"][WALLET]["receipts"]
    assert set(rows) == set(rs) == set(host["eleventh"]["held"]) | set(host["eleventh"]["items"])
    assert all(len(runs) == 5 for runs in race().values())


def test_broken_vector_or_weights_do_not_issue_a_question(archive):
    (agent, rows, rs, n), *_ = archive
    key = KEYS[0]
    r = rows[key]
    tokenize, _ = inputs(r, rs[key], n[key])
    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        start = db.snapshot(r.order)
        d = agent.observe(db, "A", r.message, tokenize, lambda _: [float("nan")] * 1024, ask=True)
        assert (
            d["action"] == "review"
            and d["reason"] == "model_failure"
            and db.snapshot(r.order) == start
        )
    obj = read(MODEL)
    obj["heads"]["vector"]["readouts"]["request"]["b"] = float("inf")
    with pytest.raises(ValueError):
        load_heads(obj)
