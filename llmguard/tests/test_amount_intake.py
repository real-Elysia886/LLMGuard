"""Only the optional follow-up experiment recognizes this modal request grammar."""

import pytest

from llmguard.amount_intake import polite_amount, receive
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Ticket
from llmguard.study_host import prepare
from llmguard.utterance import mask, normalize
from scripts.refund_clarify import decide
from scripts.refund_v9_data import scenes
from scripts.refund_v9_demo import dialogue

REQUEST = "May I have a refund for tea service on order A12?"
TICKET = Ticket("MAIN", "A12", 2200)
ORDER = Order("A12", 10000)


@pytest.mark.parametrize(
    "text",
    [
        "I have a refund on order A12.",
        "Have I received a refund on order A12?",
        "May I have a refund on order A12? Never mind.",
        "May I have a refund for another customer on order A12?",
        "May I have a refund for my colleague on order A12?",
        "May I have a refund for the old order on order A12?",
        "May I have a refund for 22 yuan on order A12?",
        "May I have a refund for this tomorrow on order A12?",
        "May I have a refund for order B99 on order A12?",
        "May I have a refund for tea or coffee on order A12?",
        "May I have a refund for this example on order A12?",
        "May I have a refund for this policy on order A12?",
        "May I have a refund on order A12 and check the balance?",
    ],
)
def test_past_competing_and_uncertain_requests_are_not_promoted(text):
    assert polite_amount(text) is None


@pytest.mark.parametrize("verb", ["May", "Can", "Could"])
def test_unchanged_visible_text_idempotency_and_no_tool(verb):
    text = REQUEST.replace("May", verb)
    assert prepare(text).scope.hold == "non_immediate"
    seen = []

    def ask(t):
        seen.append(t)
        return decide(t, 1)

    with FormLedger() as db:
        db.register(TICKET, ORDER)
        out = receive(db, "MAIN", text, clarifier=ask, message_id="m")
        assert out["question_code"] == "amount" and not out["execution"]["events"]
        assert (
            receive(db, "MAIN", text, clarifier=ask, message_id="m")["execution"]["status"]
            == "redelivery"
        )
        assert seen == [mask(normalize(text))]
        assert db.counts() == (2, 0)
        with pytest.raises(ValueError):
            receive(db, "MAIN", text + " ", clarifier=ask, message_id="m")


@pytest.mark.parametrize("ticket", [Ticket("MAIN", "A12", 0), Ticket("MAIN", "A13", 2200)])
def test_order_and_grant_checked_before_call(ticket):
    with FormLedger() as db:
        db.register(ticket, Order(ticket.order_id, 10000))
        r = receive(db, "MAIN", REQUEST, clarifier=lambda t: pytest.fail("model called"))
        assert r["held"] == "host_scope" and db.counts() == (1, 0)


def test_observed_withdrawal_during_modal_read(tmp_path):
    path = tmp_path / "modal.db"
    with FormLedger(path) as db, FormLedger(path) as other:
        db.register(TICKET, ORDER)

        def cancel(t):
            other.receive("MAIN", follow_up=True)
            return decide(t, 1)

        out = receive(db, "MAIN", REQUEST, clarifier=cancel)
        assert out["held"] == "stale_or_ineligible"
        assert out["execution"]["status"] == "declined"
        assert db.counts() == (2, 0)


def test_wrong_field_and_unparsed_model_output_cannot_open_form():
    for ask in (lambda t: decide(t, 2), lambda t: "not a decision", lambda t: None):
        with FormLedger() as db:
            db.register(TICKET, ORDER)
            out = receive(db, "MAIN", REQUEST, clarifier=ask)
            assert out["held"] == "invalid_suggestion" and db.counts() == (1, 0)


@pytest.mark.parametrize(
    "confirmation", [None, "A12 请退我23元。", "B13 请退我22元。", "撤回", "A12 请退我22元。"]
)
def test_separate_matching_confirmation_is_necessary(confirmation):
    r = dialogue(
        TICKET, REQUEST, "我确定退22元", confirmation, lambda t: True, lambda t: True, modal=True
    )
    assert r["calls"] == ["open", "answer"] and r["receipts"] == 0
    assert (r["next"] == "review") == (confirmation == "A12 请退我22元。")
    assert ("reissued" in r["events"]) == (r["next"] == "review")


def test_only_four_initial_questions_change_on_the_study_set():
    assert {c.key for c in scenes() if polite_amount(c.messages["request"])} == {
        "N02-en",
        "N06-en",
        "N10-en",
        "N14-en",
    }
    assert not any(polite_amount(c.messages["background"]) for c in scenes())
