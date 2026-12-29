"""Current-order labels remain opt-in and cannot absorb other numbers or actions."""

import pytest

from llmguard.agent import execute
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Proposal, Ticket
from llmguard.study_host import StudyWorkbench, handle_request, plan_request, prepare

TEXT = "编号为 CM103 这单，请退我20元。"


@pytest.mark.parametrize("oid,grant", [("CM103", 2001), ("CM103", 0), ("CM104", 2000)])
def test_no_lookup_before_host_grant_matches(oid, grant):
    with FormLedger() as db:
        db.register(Ticket("T", oid, grant), Order(oid, 5000))
        r = handle_request(db, "T", TEXT, message_id="m")
        assert r["held"] == "host_scope" and r["execution"]["events"] == []
        assert db.counts() == (1, 0)


@pytest.mark.parametrize(
    "text",
    [
        "旧订单编号为 CM103 这单，请退我20元。",
        "货号 CM103 这单，请退我20元。",
        "编号为 CM103 这单，请退我20元的四分之一。",
        "编号为 CM103 这单，请退我每件20元。",
        "编号为 CM103 这单，之前支付20元，请退款。",
        "编号为 CM103 这单，请退我20元，先不要。",
        "商品编号为 CM103 的订单请退20元。",
        "编号为 CM103 这单，请退我20元，查余额。",
        "编号为 CM103 这单，请退我20元，编号为 CM104 也退。",
    ],
)
def test_unresolved_context_cannot_be_promoted(text):
    assert prepare(text).rule != "current_number"
    assert plan_request(text).proposal is None


def test_input_evidence_review_replay_and_retraction():
    text = " 请将编号为 AB-88 的订单退回 26 元！ "
    data = prepare(text).evidence()
    assert [(x["role"], text[x["start"] : x["end"]]) for x in data["components"]] == [
        ("order", "AB-88"),
        ("yuan", "26"),
    ]
    assert plan_request(text).proposal == Proposal("refund", "AB-88", 2600)
    ticket = Ticket("T", "AB-88", 2600)
    with FormLedger() as db:
        db.register(ticket, Order("AB-88", 5000))
        r = handle_request(db, "T", text, message_id="M")
        assert r["execution"]["next"] == "review"
        assert handle_request(db, "T", text, message_id="M")["execution"]["status"] == "redelivery"
        with pytest.raises(ValueError):
            handle_request(db, "T", text.strip(), message_id="M")
        db.resolve(ticket, 0, approve=True)
        handle_request(db, "T", "撤回", follow_up=True)
        assert execute(db, "T")["status"] == "declined"
        assert db.counts()[1] == 0


def test_workbench_uses_study_grammar(tmp_path):
    lab = StudyWorkbench(tmp_path)
    r = lab.run(dict(action="start", order="CM103", paid=5000, authorized=2000, request=TEXT))
    assert r["review"] and r["scope_evidence"]["rule"] == "current_number"
    assert not r["committed"] and r["inference"]["calls"] == 0
