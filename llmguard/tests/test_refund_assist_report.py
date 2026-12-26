"""Cross-check representative report paths against the frozen evidence."""

import json
from types import SimpleNamespace

import pytest

from scripts.refund_assist_report import compact, flatten, render, safe_json, trials
from scripts.refund_audit import SIZES, check_index
from scripts.refund_eval import read
from scripts.refund_resolver_eval import HOST, REPORT, TRIAL
from scripts.refund_resolver_host import source
from scripts.refund_transfer_check import unpack


def test_static_report_is_network_free_and_quotes_customer_text():
    malicious = {"message": '</script><h1>&"{{CSS}}'}
    assert not set("<>&").intersection(safe_json(malicious))
    html = render(malicious)
    assert html.count("</script>") == 2
    assert "connect-src 'none'" in html and "<script src" not in html
    assert json.loads(html.split('type="application/json">')[1].split("</script>")[0]) == malicious
    with pytest.raises(ValueError):
        render({"nan": float("nan")})


def test_evidence_contains_paired_trials_and_retains_missed_targets():
    doc = check_index()
    studies = doc["studies"]
    assert [v["inputs"] for v in studies.values()] == list(SIZES)
    assert sum(v["observations"] for v in studies.values()) == 19948
    assert studies["resolver"]["failed"] == ["retained"]
    assert sum(doc["overlaps"].values()) == 125


def test_same_order_same_amount_different_beneficiary():
    _, cases, _, _ = source()
    hosts = unpack(HOST)
    live = unpack(TRIAL)["live"]
    old, new = "eighth", "ninth"
    k = "RVE025-10"
    r = cases[k]
    right = cases["RVE025-9"]
    assert r.order == right.order and r.cents == right.cents == 1200
    assert compact(live[new][right.key])["action"] == "propose"
    missed = trials(r, live[old][k], hosts[old])
    assert missed["approve"]["left"] == 8800
    assert not missed["revoke"]["receipts"]
    held = trials(r, live[new][k], hosts[new])
    assert list(held) == ["held"] and held["held"]["left"] == 10000
    assert not held["held"]["receipts"]
    k = "RVE011-3"
    record = compact(live[new][k])
    assert (
        record["calls"] == 1 and record["intent"]["margin"] >= 0.4 and not record["role"]["passed"]
    )
    assert read(REPORT)["cases"][k]["rules"]["action"] == "ask"
    with pytest.raises(ValueError):
        trials(r, live[old][r.key], hosts[new])
    with pytest.raises(ValueError):
        flatten(hosts[new]["held"][r.key], SimpleNamespace(order="DIFFERENT"))
