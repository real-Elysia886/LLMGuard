"""One masked read per message, never a new approval or payment capability."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_token_check import check_live, gates, matched, paired, token_effect
from scripts.refund_token_data import KINDS, groups
from scripts.refund_token_eval import HOST, LOCK, RACE, REPORT, TRIAL, agents
from scripts.refund_token_host import CACHE_MODES, ERRORS, failed, selected, validate_cache
from scripts.refund_token_preview import Reader, original, preview, synthetic, verify
from scripts.refund_token_replay import NEW, OLD, replay, table
from scripts.refund_token_runtime import HALF, checked_offsets, decode, pack, response, span_ids
from scripts.refund_token_scope import crossing
from scripts.refund_transfer_check import unpack


@pytest.fixture(scope="module")
def data():
    verify(offline=True)
    parts = groups()
    rows = {r.key: r for part in parts.values() for r in part}
    raw = unpack(TRIAL)
    live = raw["live"]
    return SimpleNamespace(
        rows=rows,
        parts=parts,
        plan=read(LOCK),
        raw=raw,
        live=live,
        doc=unpack(REPORT),
        host=unpack(HOST),
        agent=agents(offline=True)[NEW],
        examples=selected(rows, live),
    )


def test_single_read_and_cost(data):
    check_live(data.raw, data.plan)
    assert not data.raw["interruptions"]
    assert len(data.rows) == 5192
    shared = extra = 0
    for k in data.rows:
        a, b = (data.live[n][k] for n in (OLD, NEW))
        assert a["calls"] <= b["calls"] <= 1
        if a["calls"]:
            shared += 1
            x, y = (decode(d["vector"]) for d in (a, b))
            assert max(abs(i - j) for i, j in zip(x, y, strict=True)) <= 1e-6
        if b["calls"] and not a["calls"]:
            extra += 1
            assert a["action"] == "review" and "prediction" in b["position"]
        if a["action"] in ("stop", "discard", "propose"):
            assert data.doc["cases"][k][OLD] == data.doc["cases"][k][NEW]
    assert (shared, extra) == (1287, 76)
    assert data.doc["all"][NEW]["tokens"] == 32514


def test_preserve_original_failure_and_intervals(data):
    d = data.doc
    assert gates(d) == d["checks"] and not d["passes"]
    assert {k for k, v in gates(d).items() if not v} == {"zh", "unwanted"}
    assert d["main"]["failures"][NEW] == ["TKE032-16", "TKE001-20", "TKZ004-28"]
    assert d["external"]["failures"][NEW] == []
    main = [r for kind in KINDS for r in data.parts[kind]]
    assert table(main, d["cases"]) == d["main"]["arms"]
    assert paired(main, d["cases"], OLD) == d["paired"][OLD]
    assert d["paired"][OLD]["interval"] == [-14, 51]
    assert matched(data.parts, d["cases"]) == d["matched"]
    assert d["matched"]["all"][NEW]["complete"] == 27
    for lang, original_count, new_count in (("zh", 99, 97), ("en", 67, 86)):
        s = d["languages"][lang]["arms"]
        assert (s[OLD]["asked"], s[NEW]["asked"]) == (original_count, new_count)
    effect = token_effect(main, d["cases"], d["details"])
    assert effect == d["effect"]["main"] and (effect["lost"], effect["prevented"]) == (52, 22)
    assert d["effect"]["external"]["prevented"] == 9
    assert d["localization"]["main"]["all"]["hit_but_asked"] == 2


def test_unicode_offsets_and_partial_piece():
    text = "甲乙 它"
    ids = [1, 2, 3, 4, 151643]
    offsets = [(0, 1), (0, 1), (1, 2), (2, 4), (0, 0)]
    assert checked_offsets(text, ids, offsets) == tuple(offsets)
    assert span_ids(offsets, 0, 1) == (0, 1)
    assert not crossing(text, offsets, (3,), 3, 4)
    assert crossing("甲乙丙它", offsets, (3,), 3, 4)
    for i, bad in [(1, (2, 3)), (3, (2, 3)), (4, (3, 4)), (0, (0, False))]:
        broken = offsets.copy()
        broken[i] = bad
        with pytest.raises(ValueError):
            checked_offsets(text, ids, broken)
    with pytest.raises(ValueError):
        span_ids(offsets, 0, 5)


def test_response_requires_all_rows_finite_and_normalized():
    unit = [1.0] + [0.0] * 1023
    assert response([dict(index=0, embedding=[unit, unit])], 2)[0] == tuple(unit)
    for bad in (
        [unit],
        [unit, []],
        [unit, [0] * 1024],
        [unit, [False] * 1024],
        [unit, [float("nan")] * 1024],
    ):
        with pytest.raises(ValueError):
            response([dict(index=0, embedding=bad)], 2)
    for val in ("!", pack(unit), pack([0.0] * 1024, HALF)):
        with pytest.raises(ValueError):
            decode(val, HALF)


@pytest.mark.parametrize("key", ["TKZ002-1", "TKE001-20"])
def test_recompute_binding_and_vote(data, key):
    row, rec, n = data.rows[key], data.live[NEW][key], data.plan["lengths"][key]
    replay(data.agent, row, rec, n)
    for attr in ("hidden", "indices", "span", "sequence", "scores", "verdict", "peak"):
        copy = deepcopy(rec)
        note = copy["position"]
        ev = note["evidence"]
        if attr == "hidden":
            ev["hidden"][0] = pack(decode(rec["vector"]), HALF)
        elif attr == "indices":
            ev["index"][0] += 1
        elif attr == "span":
            ev["span"][0] += 1
        elif attr == "sequence":
            copy["sequence"]["ids"][0] += 1
        elif attr == "scores":
            note["prediction"]["scores"]["clean"] += 0.1
        elif attr == "peak":
            note["prediction"]["peak"] += 1
        else:
            copy["action"] = "propose"
        with pytest.raises(ValueError):
            replay(data.agent, row, copy, n)


@pytest.mark.parametrize("mode", ERRORS)
def test_live_reader_rejects_stored_and_invalid_evidence(data, mode):
    k = "TKZ002-1"
    result = failed(data.examples[k], mode)
    assert result == data.host["failures"][k][mode]
    assert not result["audit"]["receipts"]


def test_active_order_changes_are_local(data):
    runs = unpack(RACE)["cases"]
    assert len(runs) == 6 and sum(len(x["runs"]) for x in runs.values()) == 72
    assert runs["CPE019-7"]["source"] == "history"
    key = "TKZ002-1"
    for mode in CACHE_MODES:
        rec = runs[key]["runs"][mode]
        validate_cache(data.examples[key], mode, rec)
        assert rec["outcome"]["action"] == ("ask" if mode == "other_order" else "discard")
    for attr in ("ns", "after", "audit"):
        copy = deepcopy(runs[key]["runs"]["restore"])
        if attr == "ns":
            copy[attr]["committed"] = copy[attr]["end"]
        elif attr == "after":
            copy[attr]["epoch"] -= 2
        else:
            copy[attr]["consistent"] = False
        with pytest.raises(ValueError):
            validate_cache(data.examples[key], "restore", copy)


def test_approval_and_restatement_audit(data):
    for a in (OLD, NEW):
        doc = data.host[a]
        assert doc["held"].keys() | doc["items"].keys() == data.rows.keys()
        assert doc["held"].keys().isdisjoint(doc["items"])
        assert not any(x["receipts"] for x in doc["held"].values())
        for k, steps in doc["items"].items():
            asked = data.live[a][k]["action"] == "ask"
            assert len(steps) == (14 if asked else 6)
            for step in steps:
                receipts = step["audit"]["receipts"]
                if step["case"] in ("approve", "unrelated"):
                    assert receipts == [
                        dict(
                            ticket="B" if asked else "A",
                            revision=0,
                            amount_cents=data.rows[k].cents,
                        )
                    ]
                    assert step["statuses"][-1] == "already_committed"
                    assert any(
                        e["action"].get("host") == "approve" for e in step["audit"]["events"]
                    )
                else:
                    assert not receipts
    assert set(data.host[NEW]["consequences"]) == set(data.doc["main"]["failures"][NEW])
    assert data.host["safeguards"]["counts"] == dict(
        paid=5192, open=5192, withdrawn=5192, amount=186, scope=186, shape=186
    )


def test_preview_is_read_only_and_scoped(data, tmp_path):
    key = "TKZ002-1"
    row = data.rows[key]
    archive = (row, data.live[NEW][key], data.plan["lengths"][key])
    for mode, reason in (("ready", "current_defect"), ("absent", "parts_absent")):
        reader = Reader(Origin.CUSTOMER, mode, archive)
        out = preview(dict(case=key, origin="customer"), reader, archive=archive)
        assert out["reason"] == reason and out["reused_vector"] == (mode == "ready")
        assert out["calls"] == out["questions_sent"] == out["receipts_created"] == 0
    assert original("TKE032-16")["original_simulated_consequence"]["action"] == "ask"
    item = dict(order=row.order, cents=row.cents, message=row.message, origin="customer")
    opts = SimpleNamespace(base=tmp_path)
    results = synthetic(opts, [item, dict(item, state="withdrawn"), dict(item, origin="staff")])
    assert [x["reason"] for x in results] == [
        "tokenizer_unavailable",
        "not_new",
        "unverified_channel",
    ]
    for x in results:
        assert x["read_only"] and not x["started"] and not x["calls"]
        assert "predicate" not in x and "message" not in x
    for field in (dict(parts=["活塞"]), dict(approved=True), dict(order="ABC999")):
        with pytest.raises(ValueError):
            synthetic(opts, [dict(item, **field)])
