"""Independent regression tests for the repaired host, report, and failed research gates."""

from collections import Counter
from copy import deepcopy

import pytest

from scripts import refund_repair_report as report
from scripts.refund_audit_replay import CASES, inventory
from scripts.refund_dual import DualAgent
from scripts.refund_field import encoding, run_ticket
from scripts.refund_field_eval import DEFAULT, LIMIT, LOCK, check_revisions
from scripts.refund_field_score import score
from scripts.refund_focus import FocusAgent
from scripts.refund_form_guard import hold
from scripts.refund_handoff import Origin
from scripts.refund_sequence_source import checked
from scripts.refund_shift_data import Case
from scripts.refund_supervised import SupervisedAgent
from scripts.refund_transfer_check import unpack


def test_all_training_frames_and_insertions_survive_the_second_template():
    rows = checked()
    assert Counter(e.split for e in rows) == {"train": 1152, "dev": 576}
    marks = Counter()
    for e in rows:
        assert e.row.text[slice(*e.span)] == e.tail
        if e.row.kind in ("inside", "after", "before"):
            (span,) = e.unrelated
            assert e.tail[slice(*span)].strip()
            marks[e.row.key.split("-")[-2]] += 1
    assert marks == {"0": 432, "1": 432}


@pytest.mark.parametrize("cls", [FocusAgent, DualAgent])
def test_actual_completed_forms_cannot_be_reopened(cls):
    data = unpack(CASES)
    inv = inventory(data)
    agent = cls(Origin.CUSTOMER, catalog=inv.catalog(), book=inv.book(), offline=True)
    count = Counter()
    for key, item in data["cases"].items():
        if item["suite"] != "prospect1" or not key.startswith(("AUZ002-", "AUZ007-")):
            continue
        r = Case(**item["row"])
        old = data["originals"][cls.__name__ + "/" + key]
        new = run_ticket(agent, r, encoding(r, item), record=old)
        if item["label"] == "positive":
            assert new.get("question") == old.get("question")
            count["correct"] += new.get("question") == "intent"
        else:
            assert "question" not in new and new["action"] not in ("ask", "propose")
            count["old"] += old.get("question") == "intent" and item["label"] == "negative"
        count["total"] += 1
    assert count["total"] == 32 and count["old"] == (2 if cls is DualAgent else 1)
    if cls is DualAgent:
        assert count["correct"] > 0


@pytest.mark.parametrize(
    "message,reason",
    [
        ("谢谢退回了AUZ002这单的54元。", "refund_completed"),
        ("谢谢把AUZ002这单的54元退还给我了。", "refund_completed"),
        ("I appreciate the 54 yuan refund on AUE002.", "acknowledgement"),
        ("I appreciate the 54 yuan you refunded on AUE002.", "refund_completed"),
        ("I'd appreciate a refund of my 54 yuan on AUE002.", None),
        ("我想退回我在AUZ002付的54元。谢谢。", None),
    ],
)
def test_intent_qualifier(message, reason):
    assert hold(message) == reason


def test_field_replay_catches_a_false_question_and_a_false_rejection():
    from scripts.refund_field_eval import verified

    inv, items = verified()["hold"]
    obs = unpack(DEFAULT["hold"], LIMIT)["records"]
    agents = [
        cls(Origin.CUSTOMER, catalog=inv.catalog(), book=inv.book(), offline=True)
        for cls in (DualAgent, SupervisedAgent)
    ]
    for k, before, after in [
        ("RGE019-novel-layout", "ask", "review"),
        ("RGZ025-base-current", "ask", "review"),
        ("RGZ021-base-current", "ask", "ask"),
    ]:
        item = items[k]
        r = Case(**item["row"])
        a, b = (run_ticket(agent, r, encoding(r, item), record=obs[k]) for agent in agents)
        assert (a["action"], b["action"]) == (before, after)
        assert a["calls"] == b["calls"] == 1 and a["position_binding"] == b["position_binding"]
        assert (b.get("question") == "intent") == (after == "ask")


@pytest.fixture(scope="module")
def data():
    return report.payload()


def test_docs_and_archive_denominators(data):
    report.check_docs(data)
    assert sum(len(v["rows"]) for v in data.values()) == 7952
    controls = [r["controls"] for r in data["audit"]["rows"] if r["controls"]]
    assert len(controls) == 400 and all(len(item) == 7 for item in controls)
    assert [sum(item[name]["action"] == "ask" for item in controls) for name in controls[0]] == [
        9,
        9,
        16,
        16,
        18,
        32,
        32,
    ]
    totals = data["fresh"]["totals"]
    assert [totals[k] for k in ("wins", "losses", "lost", "expansion", "joint_reopened")] == [
        27,
        2,
        6,
        29,
        15,
    ]
    assert totals["joint_eligible"] == 40 and totals["joint_negative"] == 0
    assert totals["external_dual"] == 0 and totals["external"] == 960
    assert sum(v[1] for pair in data["fresh"]["families"].values() for v in pair.values()) == 141
    assert data["hold"]["failed"] == ["zh/coverage"]
    assert set(data["hold"]["missing"]) == {
        "zh/" + b + "/negative" for b in ("candidate", "joint_eligible", "forward")
    }
    assert data["dev"]["metrics"]["zh"]["screened"]["correct"] == 0
    assert data["hold"]["metrics"]["all"]["paired"]["interval"] == [-0.6, 0.0]
    assert data["perforation"]["metrics"]["zh"]["reach"]["forward"]["negative"] == {
        "businesses": 1,
        "rows": 1,
    }
    assert data["separation"]["metrics"]["zh"]["reach"]["read"]["negative"]["rows"] == 0


def test_drift_in_decisions_or_scoring_is_detected():
    doc = unpack(DEFAULT["hold"], LIMIT)
    entries = unpack(LOCK)["folds"]["hold"]
    doc["records"]["RGE019-novel-layout"]["action"] = "ask"
    with pytest.raises(ValueError):
        report.trial(entries, doc, LOCK)
    d = deepcopy(doc["report"]["decisions"])
    for item in d.values():
        if item["lang"] == "zh":
            item["group"] = "same"
    result = score(d)
    assert "zh/expanded/positive" in result["insufficient"] and not result["passes"]
    with pytest.raises(ValueError):
        check_revisions({"other": "hash"}, {"other": "drift"})


@pytest.mark.parametrize("name", ["grounding.py", "planner.py", "replay.py"])
def test_only_exact_lf_and_crlf_sources_match_field_lock(monkeypatch, tmp_path, name):
    from scripts import refund_lineage as lineage
    from scripts.qwen_base import sha

    source = lineage.ROOT / "llmguard" / name
    locked = unpack(LOCK)["files"]["llmguard/" + name]
    lf = source.read_bytes().replace(b"\r\n", b"\n")
    monkeypatch.setattr(lineage, "ROOT", tmp_path)
    copied = tmp_path / "llmguard" / name
    copied.parent.mkdir()
    copied.write_bytes(lf)
    assert lineage.field_sha(copied) == locked != sha(copied)
    copied.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert lineage.field_sha(copied) == sha(copied) == locked
    for changed in (lf.replace(b"\n", b"\r\n", 1), lf + b"# changed\n", lf.rstrip(b"\n")):
        copied.write_bytes(changed)
        assert lineage.field_sha(copied) != locked
    other = tmp_path / name
    other.write_bytes(lf)
    assert lineage.field_sha(other) == sha(other) != locked


def test_report_text_cannot_escape_the_json_element():
    document = report.render({"row": "</script><script>alert(1)</script>"})
    assert "</script><script>alert(1)" not in document
    assert "default-src 'none'" in document
    assert "innerHTML" not in document


def test_supplemental_bridge_read_and_control_pairs():
    from scripts import refund_focus_data as inventory
    from scripts.qwen_base import sha
    from scripts.refund_bridge_agent import BridgeAgent
    from scripts.refund_route_controls import REPORT, ROUTES, observe

    result = unpack(REPORT)["result"]
    assert result["source"] == sha(CASES)
    audit = unpack(CASES)
    assert set(result["results"]) == {route.__name__ for route in ROUTES}
    for name, records in result["results"].items():
        assert len(records) == 400
        assert sum(rec["calls"] for rec in records.values()) == result["totals"][name]["calls"]
        for key, rec in records.items():
            if audit["cases"][key]["label"] != "positive":
                assert rec["action"] not in ("ask", "propose")
    assert len(result["extra"]) == 1
    key, extra = next(iter(result["extra"].items()))
    assert not audit["originals"]["DualAgent/" + key]["calls"]
    agent = BridgeAgent(
        Origin.CUSTOMER, catalog=inventory.catalog(), book=inventory.book(), offline=True
    )
    item = audit["cases"][key]
    d = observe(agent, Case(**item["row"]), item, extra, True)
    assert d == result["results"]["BridgeAgent"][key] and d["calls"] == 1


def test_historical_training_data_can_be_replayed_but_new_jobs_identify_current_sources():
    from pathlib import Path

    from scripts import refund_components_source as source
    from scripts.qwen_base import sha
    from scripts.refund_lineage import field_sha

    file = Path(source.__file__)
    archived, _, before = source.samples()
    actual, _, after = source.samples(fingerprint=sha)
    assert archived == actual
    assert before["code"] == field_sha(file) != sha(file) == after["code"]
    assert dict(before, code=after["code"]) == after
