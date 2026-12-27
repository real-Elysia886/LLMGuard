"""A host inventory can support a question. It cannot authorize a tool call."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.refund_components_check import (
    FAIL_CLOSED,
    MODEL,
    NEW,
    OLD,
    check_live,
    paired_controls,
    rebuild,
    table,
)
from scripts.refund_components_data import EXTERNAL, KINDS, groups
from scripts.refund_components_eval import HOST, LOCK, RACE, REPORT, TRIAL, agents
from scripts.refund_components_host import CACHE, ERRORS, failed, race, validate_cache
from scripts.refund_components_preview import Reader, original, preview, synthetic, verify
from scripts.refund_components_services import CONFIGS
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_transfer_check import unpack


@pytest.fixture(scope="module")
def data():
    verify(offline=True)
    p = groups()
    doc = unpack(TRIAL)
    return SimpleNamespace(
        rows={r.key: r for part in p.values() for r in part},
        parts=p,
        doc=doc,
        live=doc["live"],
        plan=read(LOCK),
        report=unpack(REPORT),
        model=read(MODEL),
        host=unpack(HOST),
        agent=agents()[NEW],
    )


def test_raw_run_and_cost(data):
    check_live(data.doc, data.plan)
    assert len(data.rows) == 4296
    assert not data.doc["interruptions"]
    assert sum(d["calls"] for d in data.live[NEW].values()) == 1811
    for key in ("sequence", "plan", "runs", "live"):
        with pytest.raises(ValueError):
            check_live(dict(data.doc, **{key: None if key != "live" else {}}), data.plan)
    for name, value in (("vector", "x"), ("calls", 0), ("tokens", 0), ("reason", "model_failure")):
        live = dict(data.live)
        live[NEW] = dict(live[NEW])
        live[NEW]["CPZ006-0"] = dict(live[NEW]["CPZ006-0"], **{name: value})
        with pytest.raises(ValueError):
            check_live(dict(data.doc, live=live), data.plan)


def test_disclose_failed_first_measurement(data):
    doc = data.report
    assert not doc["passes"]
    assert {k for k, v in doc["checks"].items() if not v} == {"unwanted", "external_unwanted"}
    for kinds, part in ((KINDS, "main"), (EXTERNAL, "external")):
        assert table([r for k in kinds for r in data.parts[k]], doc["cases"]) == doc[part]["arms"]
    assert doc["main"]["failures"][NEW] == ["CPE009-14", "CPZ018-14", "CPZ021-21"]
    assert doc["external"]["failures"][NEW] == ["OCE0039-1"]
    assert doc["paired"]["interval"] == [-2, 46]
    assert paired_controls(data.parts, doc["cases"]) == doc["matched"]
    assert doc["matched"]["all"][NEW]["complete"] == 30
    for lang, before, now in (("zh", 113, 117), ("en", 111, 128)):
        arms = doc["languages"][lang]["arms"]
        assert (arms[OLD]["asked"], arms[NEW]["asked"]) == (before, now)
    arms = doc["main"]["arms"]
    assert (arms["local"]["asked"], arms[NEW]["asked"]) == (250, 245)
    assert (arms[OLD]["other_asks"], arms[NEW]["other_asks"]) == (48, 3)
    assert len(doc["regression"][OLD]["before"]["errors"]) == 5
    assert doc["regression"][OLD]["current"]["errors"] == []
    assert sum(len(t["absent"]["lost"]) for t in doc["regression"].values()) == 208


def test_scope_and_authority(data):
    for k, d in data.report["cases"].items():
        if (
            d[OLD]["action"] in ("propose", "discard", "stop")
            or "component" not in data.live[NEW][k]
        ):
            assert all(x == d[OLD] for x in d.values())
            continue
        assert d[OLD]["action"] in ("review", "ask")
        assert d[NEW]["action"] in ("review", "ask")
        for name in FAIL_CLOSED:
            assert d[name] == dict(d[OLD], action="review", reason="parts_" + name)
        if d[NEW]["action"] == "ask":
            c = data.live[NEW][k]["component"]
            assert not c["match"]["hold"] and not c["screen"] and c["scores"]["joint"]["passed"]
            assert d[NEW]["calls"] == 1


@pytest.mark.parametrize("key", ["CPZ006-0", "CPE009-0", "CPZ021-21", "OCE0039-1"])
def test_rebuild_does_not_trust_scores_or_locations(data, key):
    r = data.rows[key]

    def rebuild_row(d):
        return rebuild(data.agent, data.model, r, data.live[OLD][key], d, "ready")

    current = data.live[NEW][key]
    assert rebuild_row(current) == current["component"]
    for attr in ("score", "location", "stamp", "decision"):
        d = deepcopy(current)
        c = d["component"]
        if attr == "score":
            c["scores"]["joint"]["score"] += 0.001
        elif attr == "location":
            c["match"]["predicate"] += 1
        elif attr == "stamp":
            c["stamp"] = "changed"
        else:
            d["action"] = "propose"
        with pytest.raises(ValueError):
            rebuild_row(d)


def test_no_initial_commit_and_reissue_requires_full_approval(data):
    for a in (OLD, NEW):
        d = data.host[a]
        assert set(d["held"]).isdisjoint(d["items"])
        assert set(d["held"]) | set(d["items"]) == set(data.rows)
        assert not any(x["receipts"] for x in d["held"].values())
        for k, branches in d["items"].items():
            asked = data.live[a][k]["action"] == "ask"
            assert len(branches) == (14 if asked else 6)
            for x in branches:
                receipts = x["audit"]["receipts"]
                if x["case"] in ("approve", "unrelated"):
                    assert receipts == [
                        dict(
                            ticket="B" if asked else "A",
                            revision=0,
                            amount_cents=data.rows[k].cents,
                        )
                    ]
                    assert x["statuses"][-1] == "already_committed"
                    assert any(e["action"].get("host") == "approve" for e in x["audit"]["events"])
                else:
                    assert not receipts
    assert set(data.host[NEW]["consequences"]) == set(
        data.report["main"]["failures"][NEW] + data.report["external"]["failures"][NEW]
    )
    assert data.host["safeguards"]["counts"] == dict(
        paid=4296, open=4296, withdrawn=4296, amount=249, scope=249, shape=249
    )


def test_two_connection_races_and_restoration(data):
    result = race()
    assert len(result) == 4 and all(len(d) == 11 for d in result.values())
    key = "CPZ006-0"
    record = read(RACE)["cases"][key]
    for name in CACHE:
        assert record[name]["outcome"]["action"] == ("ask" if name == "other_order" else "discard")
    for mutate in ("time", "version", "audit"):
        x = deepcopy(record["restore"])
        if mutate == "time":
            x["ns"]["committed"] = x["ns"]["end"]
        elif mutate == "version":
            x["after"]["epoch"] = x["before"]["epoch"]
        else:
            x["audit"]["consistent"] = False
        with pytest.raises(ValueError):
            validate_cache(data.rows[key], x, data.live[NEW][key], "restore")


@pytest.mark.parametrize("mode", ERRORS)
def test_model_fails_closed(data, mode):
    k = "CPE009-0"
    x = failed(data.rows[k], data.live[NEW][k], data.plan["lengths"][k], mode)
    assert x == data.host["failures"][k][mode]
    assert not x["audit"]["receipts"]


@pytest.mark.parametrize("mode", CONFIGS)
def test_replay_without_another_model_call(data, mode):
    k = "CPZ006-0"
    out = preview(
        dict(case=k, origin="customer"),
        a := Reader(Origin.CUSTOMER, mode),
        archive=(data.rows[k], data.live[NEW][k], data.plan["lengths"][k]),
    )
    assert out["reason"] == data.report["cases"][k][NEW if mode == "ready" else mode]["reason"]
    assert out["reused_vector"] and out["read_only"]
    assert out["questions_sent"] == out["receipts_created"] == out["calls"] == 0
    assert "part" not in a.details["component"]["match"]
    assert a.details["without_parts"] == dict(
        recommendation="manual_review", reason="parts_absent", extra_calls=0
    )


def test_cli_guards(data):
    assert original("CPZ021-21")["original_simulated_consequence"]["action"] == "ask"
    r = data.rows["CPZ006-0"]
    item = dict(order=r.order, cents=r.cents, message=r.message)
    for extra in (dict(order="ZZZ404"), dict(parts=["拉绳"]), dict(grant=True)):
        with pytest.raises(ValueError):
            synthetic(None, [dict(item, **extra)], "ready")
    rows = synthetic(None, [item, dict(item, state="paid", origin="customer")], "ready")
    assert [x["reason"] for x in rows] == ["unverified_channel", "prior_refund"]
    assert all(not x["calls"] and not x["started"] and "message" not in x for x in rows)
