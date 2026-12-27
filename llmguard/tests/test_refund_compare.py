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
    [(10, "RCZ005-1"), (11, "RGE014-11"), (12, "CTZ007-0"), (12, "PXZ0110-0"), (12, "CTZ001-6")],
)
def test_pinned_replay(study, key):
    d = api.recorded(study, key)
    ref = unpack(CHECK)["rows"][str(study)][key]
    assert all(d[k] == v for k, v in ref.items())
    assert d["calls"] == d["questions_sent"] == d["receipts_created"] == 0
    if key in ("PXZ0110-0", "RGE014-11"):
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


def test_simulated_state_and_untrusted_source():
    for state, origin, reason in (
        ("withdrawn", "customer", "not_new"),
        ("fresh", "forwarded", "unverified_channel"),
    ):
        d = api.recorded(12, state=state, origin=api.Origin(origin))
        assert not d["reused_vector"] and d["reason"] == reason and "contrast" not in d
    with pytest.raises(ValueError):
        api.recorded(12, key="RGE014-11")


def test_smoke_and_modified_results(tmp_path):
    assert verify_live()["rows"] == 84
    d = api.read(LIVE)
    d["runs"]["12/cold"]["outputs"][0]["contrast"]["support"] = False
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
