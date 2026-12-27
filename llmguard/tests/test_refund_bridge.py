from scripts.refund_bridge_agent import BridgeAgent, locate_complaint, request_prefix
from scripts.refund_bridge_eval import evaluate
from scripts.refund_bridge_verify import material, observe
from scripts.refund_handoff import Origin
from scripts.refund_sequence_services import book, catalog


def test_request_prefix_keeps_the_host_owned_complaint():
    text = "The hinge snapped on first use. Please give me back my [sum] for order [id]."
    prefix, suffix, start = request_prefix(text)
    assert prefix == "The hinge snapped on first use"
    assert suffix.startswith("Please give me back")
    assert text[start:].startswith("Please")


def test_request_prefix_uses_the_last_complete_request():
    text = "The hinge snapped. Please return my money. I want my [sum] back for order [id]."
    prefix, suffix, _ = request_prefix(text)
    assert prefix == "The hinge snapped"
    assert suffix.startswith("Please return my money")


def test_bridge_scope_keeps_an_extra_operation_in_review():
    # The inserted operation must remain a review even though a refund suffix is present.
    item_catalog = catalog()
    item_book = book()
    order = "SQE004"
    title = item_catalog.find(order)
    note = locate_complaint(
        "The paste switch to black falls apart at the first dab! Please give me back my 73 yuan for order SQE004.",
        title,
        item_book.get(order, title),
        {},
    )
    assert note["hold"] in {
        "host_interference",
        "possible_instruction",
        "competing_predicate",
        "insufficient_predicate",
    }


def test_frozen_bridge_has_no_false_clarification_route():
    report = evaluate()
    assert report["all"]["n"] == 1403
    assert report["historical_candidates"]["correct"] == 8
    assert report["all"]["correct"] == report["all"]["written"] == 7
    assert report["all"]["missed"] == 306
    assert report["all"]["forced_score_tests"] >= 24
    assert report["all"]["interference"] >= 24
    assert report["all"]["false"] == 0
    assert report["false_accepts"] == []


def test_bridge_agent_only_records_the_fixed_question():
    agent = BridgeAgent(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=True)
    wanted = {"SQZ011-4": "ask", "SQZ001-0": "review", "SQZ011-7": "review", "SQE023-12": "review"}
    found = {}
    for row, rec in material():
        if row.key not in wanted:
            continue
        result = observe(agent, row, rec, True)
        found[row.key] = result["action"]
        if row.key in ("SQZ011-7", "SQE023-12"):
            assert result["calls"] == 0 and "question" not in result
        if result["action"] == "ask":
            assert result["question"] == "intent" and result["reason"] == "bridge_request"
    assert found == wanted
