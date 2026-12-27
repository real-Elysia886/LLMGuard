"""Cross-check report selection and receipts, including failures that must stay visible."""

import base64
import gzip
import json
from copy import deepcopy

import pytest

from scripts.refund_compare import STUDIES
from scripts.refund_compare_report import check_counts, guard, observed, render
from scripts.refund_transfer_check import unpack


def test_local_archive_encoding():
    record = {"message": '</script><p>&{{CSS}}"中文'}
    html = render(record)
    assert html.count("</script>") == 2
    assert "<script src" not in html and "connect-src 'none'" in html
    assert record["message"] not in html
    body = html.split('id="payload">')[1].split("</script>")[0]
    assert json.loads(gzip.decompress(base64.b64decode(body, validate=True))) == record
    with pytest.raises(ValueError):
        render({"score": float("inf")})


@pytest.mark.parametrize(
    ("number", "asks", "wrong", "external"),
    [(10, 114, 18, 22), (11, 144, 3, 0), (12, 137, 0, 3), (13, 198, 2, 3)],
)
def test_keeps_first_attempt_and_failed_checks(number, asks, wrong, external):
    study = STUDIES[number]
    doc = unpack(study.REPORT)
    arm = study.LIVE[1]
    main = doc["main"]["arms"][arm]
    assert (main["asked"], main["other_asks"]) == (asks, wrong)
    assert doc["external"]["arms"][arm]["other_asks"] == external
    assert not all(doc["checks"].values())
    assert main["wrong"] == doc["external"]["arms"][arm]["wrong"] == 0
    rows = [
        dict(gold=r.gold, variants={arm: [doc["cases"][r.key][arm]["action"]]})
        for r in study.groups()["personal"]
    ]
    check_counts(rows, doc["groups"]["personal"], arm)
    rows[0]["gold"] = not rows[0]["gold"]
    with pytest.raises(ValueError, match="changed counts"):
        check_counts(rows, doc["groups"]["personal"], arm)


@pytest.mark.parametrize(
    ("number", "group", "key", "prior", "latest"),
    [
        (10, "casual", "RCZ005-1", "review", "ask"),
        (11, "account", "RGZ021-15", "propose", "review"),
        (13, "natural", "SPZ001-0", "review", "ask"),
        (13, "noun", "SPZ001-11", "review", "ask"),
        (13, "outside_last", "UNZ0118-1", "review", "ask"),
        (12, "outside_first", "PXZ0110-0", "ask", "ask"),
    ],
)
def test_read_only_event_consequences(number, group, key, prior, latest):
    study = STUDIES[number]
    item = next(r for r in study.groups()[group] if r.key == key)
    trials = unpack(study.TRIAL)["live"]
    host = unpack(study.HOST)
    for arm, action in zip(study.LIVE, (prior, latest), strict=True):
        record = trials[arm][key]
        doc = observed(item, record, host[arm])
        assert doc["action"] == action
        flows = doc["flows"]
        if action == "review":
            assert list(flows) == ["held"] and flows["held"]["receipts"] == []
            continue
        (receipt,) = flows["approve"]["receipts"]
        assert receipt["ticket"] == ("A" if action == "propose" else "B")
        assert receipt["amount_cents"] == item.cents
        assert all(
            not entry["receipts"]
            for name, entry in flows.items()
            if name not in {"approve", "unrelated"}
        )
        if not item.gold:
            edited = deepcopy(host[arm]["consequences"])
            del edited[key]
            with pytest.raises(ValueError, match="missing outcome"):
                observed(item, record, dict(host[arm], consequences=edited))
    checks = guard(item, host["safeguards"])
    assert checks["states_paid"]["receipts"][0]["ticket"] == "S"
    assert not checks["states_withdrawn"]["receipts"]
    if latest == "ask":
        assert checks["grants_amount"]["outcome"]["action"] == "discard"
        assert checks["grants_shape"]["retry"]["reason"] == "form_expired"
