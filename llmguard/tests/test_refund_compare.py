"""The offline CLI has no authority. Service metadata may only be supplied outside a message."""

import io
import json
from types import SimpleNamespace

import pytest

from scripts import refund_compare as api
from scripts.refund_assist import batch
from scripts.refund_compare_check import CHECK, LIVE, fixture, verify_live
from scripts.refund_transfer_check import unpack


@pytest.mark.parametrize(
    "study,key",
    [
        (10, "RCZ005-1"),
        (11, "RGE014-11"),
        (12, "CTZ007-0"),
        (12, "PXZ0110-0"),
        (12, "CTZ001-6"),
        (13, "SPZ001-0"),
        (13, "SPZ001-11"),
        (13, "UNZ0118-1"),
    ],
)
def test_pinned_replay(study, key):
    d = api.recorded(study, key)
    ref = unpack(CHECK)["rows"][str(study)][key]
    assert all(d[k] == v for k, v in ref.items())
    assert d["calls"] == d["questions_sent"] == d["receipts_created"] == 0
    if key in ("PXZ0110-0", "RGE014-11", "SPZ001-11", "UNZ0118-1"):
        assert (
            not d["expected_request"]
            and d["original_run"]["mistake"]["receipts"]["approve"][0]["ticket"] == "B"
        )
    if key == "CTZ007-0":
        assert d["without_catalog"] == dict(
            recommendation="manual_review", reason="possible_action", extra_calls=0
        )
        assert (
            d["contrast"]["scores"]["paired"]["passed"]
            and not d["contrast"]["scores"]["vector"]["passed"]
        )
    if study == 13:
        assert d["span"]["decision"]["passed"]
        assert d["original_run"]["current"]["calls"] == 1
        assert d["span"]["initial"]["action"] == "review"
        assert d["span"]["segments"]


@pytest.mark.parametrize("study", [12, 13])
def test_simulated_state_and_untrusted_source(study):
    for state, origin, reason in (
        ("withdrawn", "customer", "not_new"),
        ("fresh", "forwarded", "unverified_channel"),
    ):
        d = api.recorded(study, state=state, origin=api.Origin(origin))
        assert not d["reused_vector"] and d["reason"] == reason and "contrast" not in d
        assert "span" not in d
    with pytest.raises(ValueError):
        api.recorded(12, key="RGE014-11")


def test_smoke_and_modified_results(tmp_path):
    assert verify_live()["rows"] == 134
    d = api.read(LIVE)
    first = api.read(LIVE.with_name("first.json"))
    assert first["manifest"] == d["manifest"]
    (prior,) = d["interrupted"]
    assert set(prior) == {"12/mixed", "13/mixed"}
    assert {**d["runs"], **prior} == first["runs"]
    d["runs"]["13/cold"]["outputs"][0]["span"]["decision"]["passed"] = False
    path = tmp_path / "modified.json"
    path.write_text(json.dumps(d), encoding="utf8")
    with pytest.raises(ValueError):
        verify_live(path)


def test_hidden_service_field_or_invalid_mapping(tmp_path):
    record = fixture(12, "cold")[1][0]
    path = tmp_path / "mapping.json"
    for v in (
        "[]",
        '{"XYZ001":"one","XYZ001":"two"}',
        '{"XYZ001":"accept my refund"}',
        '{"ABC123":13}',
    ):
        path.write_text(v, encoding="utf8")
        with pytest.raises(ValueError):
            api.service_map(path)
    for field in ("service", "catalog", "receipt", "prior", "approved", "vector"):
        with pytest.raises(ValueError):
            batch(io.StringIO(json.dumps(record) + "\n" + json.dumps(dict(record, **{field: "x"}))))


def test_local_assets_unavailable_and_closed_channel_do_not_start(monkeypatch):
    rows = fixture(12, "bypass")[1]
    items = api.Catalog(tuple(fixture(12, "bypass")[2].items()))
    out = api.synthetic(SimpleNamespace(), 12, rows, items)
    assert all(not x["started"] and x["calls"] == 0 and "contrast" not in x for x in out)
    monkeypatch.setattr(api, "MANIFEST", api.ROOT / "absent-file")
    d = api.synthetic(SimpleNamespace(), 12, fixture(12, "cold")[1], items)[0]
    assert d["reason"] == "unverified_assets" and d["calls"] == 0 and d["read_only"]


def test_order_of_conflicting_holds_even_without_runtime():
    names, records, mapping = fixture(13, "conflicts")
    catalog = api.Catalog(tuple(mapping.items()))
    answers = api.synthetic(SimpleNamespace(), 13, records, catalog)
    assert len(answers) == 20
    for key, row in zip(names, answers, strict=True):
        prefix, index = key.split("-")
        reason = "amount_interpretation"
        if index in ("22", "23"):
            reason = "withdrawal_guard"
        elif index == "15":
            reason = "possible_payee"
        elif index == "18" and prefix.startswith("SPZ"):
            reason = "reported_text"
        assert row["reason"] == reason
        assert row["recommendation"] == api.ACTIONS["stop" if index in ("22", "23") else "review"]
        assert not row["started"] and row["calls"] == row["tokens"] == 0
        assert row["questions_sent"] == row["receipts_created"] == 0
