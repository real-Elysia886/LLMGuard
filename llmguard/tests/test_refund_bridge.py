import gzip
import json

from llmguard.utterance import mask, normalize
from scripts.refund_bridge_agent import BridgeAgent, locate_complaint, request_prefix
from scripts.refund_bridge_eval import evaluate
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_handoff import Origin
from scripts.refund_history_check import setup
from scripts.refund_sequence_data import groups
from scripts.refund_sequence_services import book, catalog
from scripts.refund_token_agent import Stored
from scripts.refund_token_runtime import decode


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
    assert report["all"]["correct"] == 8
    assert report["all"]["false"] == 0
    assert report["false_accepts"] == []


def test_bridge_agent_only_records_the_fixed_question(tmp_path):
    rows = {r.key: r for part in groups().values() for r in part}
    with gzip.open("evidence/sequence/bridge-live.json.gz", "rt", encoding="utf8") as stream:
        vectors = {r["key"]: r for r in json.load(stream)["rows"]}
    agent = BridgeAgent(Origin.CUSTOMER, catalog=catalog(), book=book(), offline=True)
    for key, expected in (("SQZ011-4", "ask"), ("SQZ001-0", "review")):
        row, item = rows[key], vectors[key]
        ids = [0] * (item["tokens"] - 1) + [151643]
        text = mask(normalize(row.message))
        n = len(ids) - 1
        offsets = [(i * len(text) // n, (i + 1) * len(text) // n) for i in range(n)] + [(0, 0)]
        vector = decode(item["vector"])

        def tokenize(value, ids=ids, text=text):
            assert value == text
            return ids

        def infer(value, text=text, ids=ids, offsets=offsets, vector=vector):
            return Stored(text, tuple(ids), tuple(offsets), tuple(vector), None)

        with CooperativeLedger() as db:
            setup(db, row, "fresh")
            result = agent.observe(db, "A", row.message, tokenize, infer, ask=True)
            assert result["action"] == expected
            if expected == "ask":
                assert result["reason"] == "bridge_request"
                assert result["question"] == "intent"
            else:
                assert result["reason"] == "context_guard"
            assert db.counts()[1] == 0
