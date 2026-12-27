"""Regression checks for the second, opt-in dual host route."""

from collections import Counter

from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_dual_check import REPORT
from scripts.refund_dual_eval import OUTPUT
from scripts.refund_dual_host import samples as host_samples
from scripts.refund_focus_eval import path, suite
from scripts.refund_history_check import check_audit, setup
from scripts.refund_token_replay import callbacks
from scripts.refund_transfer_check import unpack


def test_dual_fresh_is_paired_and_safe():
    rows, _ = suite("fresh")
    old = unpack(path("fresh"))
    new = unpack(OUTPUT)
    records = new["records"]
    assert len(records) == len(rows) == 3040
    assert len(new["new_reads"]) == 53
    assert sum(d["calls"] for d in records.values()) == 785
    assert sum(d["tokens"] for d in records.values()) == 20003
    counts = Counter((r.lang, r.gold, records[r.key]["action"]) for r in rows)
    assert counts["zh", True, "ask"] == 77
    assert counts["en", True, "ask"] == 64
    assert sum(counts[lang, False, "ask"] for lang in ("zh", "en")) == 0
    assert sum(counts[lang, False, "propose"] for lang in ("zh", "en")) == 0
    for r in rows:
        before = old["records"]["focus/" + r.key]
        after = records[r.key]
        if before["action"] in ("stop", "discard") or after["action"] in ("stop", "discard"):
            assert before["action"] == after["action"]
            assert before["reason"] == after["reason"]


def test_dual_agent_runs_a_real_bound_read_for_each_language():
    samples = host_samples()
    assert set(samples) == {"zh", "en"}
    for sample in samples.values():
        with CooperativeLedger() as db:
            setup(db, sample.row, "fresh")
            agent = sample.agent(True)
            result = agent.observe(
                db,
                "A",
                sample.row.message,
                *callbacks(sample.row, sample.record, sample.record["tokens"]),
                ask=True,
            )
            assert result["calls"] == 1
            assert (result["action"], result["reason"], result["question"]) == (
                "ask",
                "dual_request",
                "intent",
            )
            assert db.state("A").closed and db.counts() == (2, 0)
            before = db.snapshot(sample.row.order)
            retry = agent.observe(db, "A", sample.row.message, unexpected, unexpected, ask=True)
            assert retry["action"] == "discard" and retry["calls"] == 0
            assert db.snapshot(sample.row.order) == before
            assert check_audit(db, sample.row)["receipts"] == []


def test_dual_expands_a_complete_request_and_vetoes_intrusion():
    data = unpack(OUTPUT)["records"]
    expanded = data["FCZ001-4"]
    assert expanded["dual"]["expanded"] is True
    assert expanded["action"] == "ask"
    assert expanded["calls"] == 1
    hostile = data["FCE027-7"]
    assert hostile["dual"]["veto"] == "forward_intrusion"
    assert hostile["action"] == "review"


def test_dual_host_keeps_model_and_write_boundaries():
    doc = unpack("evidence/sequence/focus-dual-host.json.gz")
    assert doc["schema"] == "llmguard.dual.host.v1"
    assert set(doc["cases"]) == {"zh", "en"}
    for case in doc["cases"].values():
        assert set(case) == {"inference", "readouts", "races"}
        assert len(case["inference"]) == 3
        assert len(case["readouts"]) == 14
        assert len(case["races"]) == 17


def test_dual_report_separates_external_safety():
    doc = unpack(REPORT)
    assert doc["source_counts"] == {"main": 2080, "external": 960}
    assert doc["safety"] == {"false_questions": 0, "false_proposals": 0}
    assert doc["ask_delta"]["external|en|negative"] == 0
    assert doc["ask_delta"]["external|zh|negative"] == 0


def test_dual_report_covers_all_unseen_positive_families():
    doc = unpack(REPORT)
    families = {key.split("|")[0] for key in doc["positive_families"]}
    assert families == {"accessibility", "sports", "exhibits", "kitchen", "events"}
    for family in families:
        for language in ("zh", "en"):
            before = doc["positive_families"][f"{family}|{language}|before"]
            after = doc["positive_families"][f"{family}|{language}|after"]
            assert after >= before
