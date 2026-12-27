"""The readout sees one verified sequence. Check the decisions, not just the manifest hashes."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_sequence_agreement import CEILING, MINIMUM, decision
from scripts.refund_sequence_check import bootstrap, check_live, gates, matched
from scripts.refund_sequence_data import EXTERNAL, KINDS, audit, material
from scripts.refund_sequence_eval import HOST, LOCK, RACE, REPORT, TRIAL, agents
from scripts.refund_sequence_host import CORRUPT, POST, corrupt_head, late
from scripts.refund_sequence_model import Network, params
from scripts.refund_sequence_preview import EXAMPLE, Reader, original, preview, synthetic, verify
from scripts.refund_sequence_race import CACHE_MODES, MODES, Sample, validate_cache
from scripts.refund_sequence_replay import (
    LIMIT,
    LIVE,
    NEW,
    OLD,
    REGRESSION,
    alignment,
    rerun,
    stats,
    variants,
)
from scripts.refund_transfer_check import unpack


@pytest.fixture(scope="module")
def data():
    verify(offline=True)
    parts, marks = material()
    rows = {r.key: r for part in parts.values() for r in part}
    live = unpack(TRIAL, LIMIT)
    return SimpleNamespace(
        parts=parts,
        rows=rows,
        marks=marks,
        raw=live,
        live=live["live"],
        plan=read(LOCK),
        doc=unpack(REPORT, LIMIT),
        host=unpack(HOST, LIMIT),
        agent=agents(offline=True)[NEW],
        sample=Sample(rows[EXAMPLE], live["live"][NEW][EXAMPLE], "new"),
    )


def test_frozen_coverage_and_invariants(data):
    check_live(data.raw, data.plan)
    assert not data.raw["interruptions"]
    assert audit(full=False) == data.plan["study"]
    assert len(data.rows) == 8424 and len(data.marks) == 3264
    assert set(data.doc["cases"]) == set(data.rows)
    for k in data.rows:
        a, b = (data.live[arm][k] for arm in LIVE)
        alignment(a, b, k)
        if "contextual" in b:
            assert a["calls"] == 1 and "prediction" in a["position"]
            assert a["action"] in ("ask", "review") and b["action"] in ("ask", "review")
        else:
            assert data.doc["cases"][k][OLD] == data.doc["cases"][k][NEW]
    assert data.doc["all"][NEW]["tokens"] == 44228
    assert data.doc["all"][NEW]["calls"] == 1784


def test_preserve_failures_and_paired_uncertainty(data):
    d = data.doc
    cases = d["cases"]
    main = [r for k in KINDS for r in data.parts[k]]
    outside = [r for k in EXTERNAL for r in data.parts[k]]
    assert stats(main, cases) == d["main"]["all"]
    assert stats(outside, cases) == d["external"]["all"]
    assert d["main"]["errors"][NEW] == ["SQE033-13", "SQZ018-26", "SQE056-26", "SQZ019-28"]
    assert not d["external"]["errors"][NEW]
    assert gates(d) == d["checks"] and not d["passes"]
    assert {k for k, ok in gates(d).items() if not ok} == {"prior", "unwanted"}
    match = matched(data.parts, cases)
    assert match == d["matched"] and match["all"][NEW]["complete"] == 48
    assert bootstrap(main, cases, match) == d["bootstrap"]
    assert d["bootstrap"]["arms"][OLD]["interval"] == [-3, 65]
    assert d["bootstrap"]["matched"]["interval"] == [-1, 34]
    history = unpack(REGRESSION)
    assert history["fourteen"]["errors"][NEW] == ["CPE030-20"]
    assert history["fifteen"]["errors"][NEW] == []


def test_limits_and_layers():
    assert decision(MINIMUM, CEILING, 0.5, 0.5) == "extra_operation"
    assert decision(MINIMUM, CEILING - 1e-7, 0.5, 0.5) is None
    assert decision(MINIMUM - 1e-7, CEILING - 1, 0.5, 0.5) == "context_uncertain"
    assert decision(MINIMUM, CEILING - 1, 0.499, 0.5) == "insufficient_fault"
    assert sum(a * b for a, b in params("bidirectional").values()) == 40169
    with pytest.raises(ValueError):
        Network("bidirectional", {})


@pytest.mark.parametrize("key", [EXAMPLE, "SQE033-13", "SQE040-0", "SQZ019-28"])
def test_rebuild_and_reject_altered_scores(data, key):
    rec = data.live[NEW][key]
    r, n = data.rows[key], data.plan["lengths"][key]
    rerun(data.agent, r, rec, n)
    assert variants(rec)[NEW] == data.doc["cases"][key][NEW]
    for tag in (
        "span",
        "index",
        "hidden",
        "body",
        "score",
        "peak",
        "tag",
        "state",
        "reason",
        "action",
        "binding",
    ):
        d = deepcopy(rec)
        ev = d["position"]["evidence"]
        ctx = d["contextual"]
        p = ctx["standalone"]["readouts"]["bidirectional"]
        if tag == "span":
            ev["span"][0] += 1
        elif tag == "index":
            ev["index"][0] += 1
        elif tag == "hidden":
            ev["hidden"][0] = "!"
        elif tag == "body":
            d["sequence"]["ids"][0] += 1
        elif tag in ("score", "peak"):
            p[tag] += 1
        elif tag == "tag":
            p["tags"][0] += 0.03
        elif tag == "state":
            ctx["agreement"]["state"] += 0.1
        elif tag == "reason":
            ctx["agreement"]["reason"] = "propose"
        elif tag == "binding":
            ev["binding"] = "a" * 64
        else:
            d["action"] = "propose"
        with pytest.raises(ValueError):
            rerun(data.agent, r, d, n)


@pytest.mark.parametrize("mode", CORRUPT)
def test_host_checks_model_output(data, mode):
    checked = corrupt_head(data.sample, mode)
    assert checked == data.host["errors"]["readouts"][EXAMPLE][mode]
    assert not checked["audit"]["receipts"]


@pytest.mark.parametrize("mode", POST)
def test_changes_before_final_write(data, mode, tmp_path):
    checked = late(tmp_path / "state.db", data.sample, mode)
    assert digest(checked) == digest(data.host["errors"]["interleavings"][EXAMPLE][mode])
    assert not checked["audit"]["audit"]["receipts"]
    assert checked["result"]["action"] == (
        "ask" if mode.endswith(("other_order", "unrelated")) else "discard"
    )


def test_both_branches_and_receipts(data):
    for a in LIVE:
        audit = data.host[a]
        assert set(audit["errors"]) == set(
            data.doc["main"]["errors"][a] + data.doc["external"]["errors"][a]
        )
        assert audit["held"].keys() | audit["items"].keys() == data.rows.keys()
        assert audit["held"].keys().isdisjoint(audit["items"])
        assert not any(x["receipts"] for x in audit["held"].values())
        for k, flows in audit["items"].items():
            ask = data.live[a][k]["action"] == "ask"
            assert len(flows) == (14 if ask else 6)
            for item in flows:
                receipts = item["audit"]["receipts"]
                if item["case"] in ("approve", "unrelated"):
                    assert receipts == [
                        dict(
                            ticket="B" if ask else "A", revision=0, amount_cents=data.rows[k].cents
                        )
                    ]
                    assert item["statuses"][-1] == "already_committed"
                    assert any(
                        e["action"].get("host") == "approve" for e in item["audit"]["events"]
                    )
                else:
                    assert not receipts
    assert data.host["safeguards"]["counts"] == dict(
        paid=8424, open=8424, withdrawn=8424, amount=228, scope=228, shape=228
    )
    assert list(data.host["channels"].values()) == [8424] * 3


def test_live_overlap_and_restore(data):
    items = unpack(RACE)["cases"]
    assert len(items) == 6 and items["CPE019-7"]["source"] == "history"
    for entry in items.values():
        assert set(entry["runs"]) == set(MODES + CACHE_MODES)
        for mode, run in entry["runs"].items():
            ns = run["ns"]
            assert 0 == ns["start"] <= ns["begin"] < ns["committed"] < ns["end"]
            if mode not in ("other_order", "unrelated"):
                assert run["outcome"]["action"] == "discard"
    restore = items[EXAMPLE]["runs"]["restore"]
    validate_cache(data.sample, "restore", restore)
    broken = deepcopy(restore)
    broken["after"]["epoch"] -= 2
    with pytest.raises(ValueError):
        validate_cache(data.sample, "restore", broken)


def test_readonly_and_absent(data, tmp_path):
    s = data.sample
    archive = s.row, s.record, s.record["tokens"]
    for name, action in (("ready", "consider_clarification"), ("absent", "manual_review")):
        reader = Reader(Origin.CUSTOMER, name, archive)
        out = preview(dict(case=EXAMPLE, origin="customer"), reader, archive=archive)
        assert out["recommendation"] == action
        assert out["calls"] == out["questions_sent"] == out["receipts_created"] == 0
        assert ("context" in reader.details) == (name == "ready")
    error = original("SQZ019-28")
    assert not error["eligible"] and error["original_simulated_consequence"]["action"] == "ask"
    ticket = dict(order=s.row.order, cents=s.row.cents, message=s.row.message)
    batch = [
        ticket,
        dict(ticket, origin="customer"),
        dict(ticket, origin="customer", state="withdrawn"),
    ]
    out = synthetic(SimpleNamespace(base=tmp_path), batch)
    assert [v["reason"] for v in out] == ["unverified_channel", "tokenizer_unavailable", "not_new"]
    for v in out:
        assert v["read_only"] and not v["calls"] and "message" not in v
        assert s.row.order not in str(v)
