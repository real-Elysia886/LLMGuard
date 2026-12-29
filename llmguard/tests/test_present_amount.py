"""Post-study controls. Neither the archived filter nor its scores change."""

import pytest

from llmguard.amount_intake import receive
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Ticket
from llmguard.present_amount import PresentAmountLedger
from llmguard.utterance import mask, normalize
from scripts.refund_clarify import decide
from scripts.refund_v9_demo import dialogue
from scripts.refund_v10_data import scenes

TICKET = Ticket("MAIN", "RP549", 4200)
OPENING = "Please return my money for bicycle bell tuning order RP549."
REPLY = "I have made my choice and want 42 yuan returned"
FULL = "RP549 请退我42元。"


def run(reply, reader, restatement=FULL, ledger=PresentAmountLedger):
    return dialogue(
        TICKET, OPENING, reply, restatement, lambda _: True, reader, modal=True, ledger=ledger
    )


@pytest.mark.parametrize(
    "text",
    [
        REPLY,
        "I want 42 yuan returned",
        "I would like 42 yuan refunded now.",
        "I want 42.00 yuan to be returned please!",
    ],
)
def test_only_reader_sees_original_masked_reply(text):
    assert run(text, lambda _: True, ledger=FormLedger)["advice"]["reason"] == "scope"
    seen = []
    r = run(text, lambda t: seen.append(t) is None)
    assert seen == [mask(normalize(text))]
    assert r["next"] == "review" and not r["receipts"]
    assert run(text, lambda _: False)["next"] == "closed"
    assert run(text, lambda _: 1)["advice"]["reason"] == "invalid"


@pytest.mark.parametrize(
    "text",
    [
        "I had 42 yuan returned",
        "I already had 42 yuan refunded",
        "I wanted 42 yuan returned",
        "I want 42 yuan returned later",
        "I want 42 yuan returned if possible",
        "I want 42 yuan returned?",
        "I want 42 yuan returned. Actually, cancel.",
        "I want 42 yuan returned on order RP550",
        "I want 42 yuan returned or 30 yuan refunded",
        "I want 42.01 yuan returned",
        "I want 42.001 yuan returned",
        "My friend said: I want 42 yuan returned",
        "I do not want 42 yuan returned",
    ],
)
def test_past_uncertain_conflicting_or_mismatched_reply_is_not_promoted(text):
    r = run(text, lambda _: pytest.fail("no inference"))
    assert r["calls"] == ["open"] and r["next"] == "closed"
    assert "reissued" not in r["events"] and not r["receipts"]


@pytest.mark.parametrize("text", [None, "撤回", "RP550 请退我42元。", "RP549 请退我41元。"])
def test_reply_does_not_substitute_for_a_matching_confirmation(text):
    r = run(REPLY, lambda _: True, text)
    assert r["advice"]["confirm"] and "reissued" not in r["events"] and not r["receipts"]


def test_equivalent_retries_share_one_inference_and_correction_closes(tmp_path):
    path = tmp_path / "test.sqlite"
    with PresentAmountLedger(path) as db:
        db.register(TICKET, Order("RP549", 10000))
        receive(db, "MAIN", OPENING, clarifier=lambda t: decide(t, 1))
        assert db.review_amount("MAIN", REPLY, lambda _: True).confirm
    with PresentAmountLedger(path) as db:
        for s in (REPLY, REPLY.replace("returned", "refunded now.")):
            assert (
                db.review_amount("MAIN", s, lambda _: pytest.fail("repeat")).reason
                == "already_reviewed"
            )
        assert (
            db.review_amount("MAIN", "I had 42 yuan returned", lambda _: pytest.fail("past")).reason
            == "scope"
        )
        assert db.recovery("MAIN")["next"] == "closed"


def test_only_one_study_reply_changes_with_an_affirmative_reader():
    differences = []
    for c in scenes():
        for k in ("chosen", "history", "ceiling", "unsure", "cancel", "mismatch"):
            with FormLedger() as original, PresentAmountLedger() as current:
                states = []
                for db in (original, current):
                    c.register(db)
                    receive(db, "MAIN", c.messages["request"], clarifier=lambda t: decide(t, 1))
                    states.append(db.review_amount("MAIN", c.messages[k], lambda _: True))
                if states[0] != states[1]:
                    differences.append((c.key, k, states[0].reason, states[1].reason))
    assert differences == [("P06-en", "chosen", "scope", "confirm")]
