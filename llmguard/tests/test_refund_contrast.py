"""Check archived errors as carefully as successful matched contrasts."""

from copy import deepcopy

import pytest

from scripts.refund_contrast_agent import Scoped
from scripts.refund_contrast_check import variants
from scripts.refund_contrast_data import catalog
from scripts.refund_contrast_eval import HOST, REPORT, TRIAL
from scripts.refund_contrast_host import KEYS, race, source
from scripts.refund_contrast_lexicon import lookup
from scripts.refund_contrast_scope import evidence
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_cooperation_check import inputs
from scripts.refund_dialogue_host import FORM, REVIEW, exercise
from scripts.refund_handoff import Origin
from scripts.refund_history_check import setup
from scripts.refund_resolver_check import observe
from scripts.refund_transfer_check import unpack

EXTERNAL = ("PXZ0110-0", "PXZ0120-0", "PXZ0161-0")


@pytest.fixture(scope="module")
def archive():
    return (
        source(),
        unpack(TRIAL)["live"]["eleventh"],
        unpack(REPORT),
        unpack(HOST),
        Scoped(Origin.CUSTOMER),
    )


def test_casefold_pronoun_and_trailing_fragments():
    table = lookup()
    assert len(table) == 43418
    assert evidence("The fan is cracked i want a refund", None, table) == dict(
        channel="english", hold=None
    )
    for lead in (
        "The wheels are stuck desktop please give me a refund",
        "The fan is cracked she wants a refund",
        "轮子根本不转桌面我想办退费",
    ):
        assert evidence(lead, None, table)["hold"]


@pytest.mark.parametrize(
    "key", (*KEYS, *EXTERNAL, "CTZ001-6", "CTE021-10", "CTZ001-5", "CTZ009-8", "CTE028-2")
)
def test_all_counterfactuals(archive, key):
    (agent, rows, rs, n), old, doc, _, absent = archive
    r = rows[key]
    x = observe(agent.base, r, n[key], old[key], old[key])
    y = observe(agent, r, n[key], old[key], rs[key])
    z = observe(absent, r, n[key], old[key])
    args = (z, agent, catalog().find(r.order))
    assert variants(r, x, y, *args) == doc["cases"][key]
    if key in KEYS[:2]:
        assert x["action"] == z["action"] == "review" and y["reason"] == "isolated_request"
    if key == "CTZ001-6":
        assert (
            x["action"] == "ask"
            and y["reason"] == "possible_action"
            and not y["contrast"]["scores"]
        )
    if key in EXTERNAL or key in KEYS[:2]:
        for field in ("score", "cut", "passed"):
            forged = deepcopy(y)
            s = forged["contrast"]["scores"]["paired"]
            s[field] = not s[field] if field == "passed" else s[field] + 1.0
            with pytest.raises(ValueError):
                variants(r, x, forged, *args)


@pytest.mark.parametrize("key", (*EXTERNAL, *KEYS[:2]))
@pytest.mark.parametrize("scenario", (*FORM, *REVIEW))
def test_cost_of_mistaken_and_valid_questions(archive, key, scenario):
    (agent, rows, rs, n), _, _, host, _ = archive
    item = exercise(agent, rows[key], rs[key], n[key], scenario)
    assert item in host["twelfth"]["items"][key]
    assert bool(item["audit"]["receipts"]) == (scenario in ("approve", "unrelated"))
    assert all(x["ticket"] == "B" for x in item["audit"]["receipts"])


def test_errors_positions_losses_and_history(archive):
    (agent, rows, rs, n), _, doc, host, _ = archive
    assert [k for k, v in doc["checks"].items() if not v] == ["support_unwanted"] and not doc[
        "passes"
    ]
    assert doc["external"]["failures"]["twelfth"] == list(EXTERNAL)
    assert doc["main"]["failures"]["twelfth"] == []
    assert len(doc["sources"]) == 203 and doc["paired"]["interval"] == [6, 37]
    assert len(doc["catalog_changes"]) == 121
    assert [
        (v["asked"], v["correct"], v["other_asks"], v["wrong"])
        for v in (
            doc["main"]["arms"][k]
            for k in ("eleventh", "twelfth", "no_catalog", "without_table", "joint")
        )
    ] == [(115, 16, 49, 0), (137, 16, 0, 0), (32, 0, 0, 0), (113, 16, 0, 0), (142, 16, 2, 0)]
    assert [
        (v["kept"], v["isolated"], v["complete"])
        for v in (doc["matched"]["all"][k] for k in ("eleventh", "twelfth"))
    ] == [(19, 9, 3), (7, 7, 7)]
    assert len(doc["groups"]["natural"]["missed"]) == 96 and len(doc["main"]["missed"]) == 423
    assert all(not d["added"] and not d["errors"] for d in doc["regression"].values())
    assert set(host["twelfth"]["consequences"]) == set(EXTERNAL)
    assert set(rows) == set(rs) == set(host["twelfth"]["items"]) | set(host["twelfth"]["held"])
    assert all(len(v) == 5 for v in race().values())


@pytest.mark.parametrize("mode", ("nonfinite", "short", "revoked"))
def test_failed_encoding_and_racing_withdrawal(archive, mode):
    (agent, rows, rs, n), *_ = archive
    key = KEYS[0]
    r = rows[key]
    tokenize, vector = inputs(r, rs[key], n[key])
    with CooperativeLedger() as db:
        setup(db, r, "fresh")

        def infer(ids):
            if mode == "revoked":
                db.receive("A", follow_up=True)
                return vector(ids)
            return [0.1] * 1023 if mode == "short" else [float("nan")] * 1024

        d = agent.observe(db, "A", r.message, tokenize, infer, ask=True)
        assert d["reason"] == ("order_changed" if mode == "revoked" else "model_failure")
        assert (
            d["calls"] == 1
            and "question" not in d
            and db.counts() == (2 if mode == "revoked" else 1, 0)
        )
