"""A lexical role may narrow the question path, never the booking or approval checks."""

from copy import deepcopy

import pytest

from scripts.refund_contrast_agent import Scoped
from scripts.refund_contrast_fit import MODEL, load
from scripts.refund_contrast_gate import settings
from scripts.refund_contrast_lexicon import inputs, lookup
from scripts.refund_contrast_scope import evidence
from scripts.refund_eval import read
from scripts.refund_grounding_data import catalog
from scripts.refund_grounding_host import source
from scripts.refund_handoff import Origin
from scripts.refund_resolver_check import observe


@pytest.fixture(scope="module")
def terms():
    return lookup()


@pytest.mark.parametrize(
    "text",
    (
        "The fan is cracked I want a refund",
        "The wheels are stuck please give me a refund",
        "The steps are slippery can I get a refund",
        "风扇不转了我想退款",
    ),
)
def test_no_pronoun_from_partial_word(terms, text):
    assert evidence(text, None, terms)["hold"] is None


@pytest.mark.parametrize(
    ("fragment", "reason"),
    (
        ("desktop", "trailing_fragment"),
        ("pack chopsticks", "possible_action"),
    ),
)
def test_unexplained_token_before_request(terms, fragment, reason):
    text = f"The wheels are stuck {fragment} please give me a refund"
    assert evidence(text, None, terms)["hold"] == reason
    assert evidence(text, None, {})["hold"] is None


def test_only_an_exact_order_name_explains_the_whole_request(terms):
    phrase = "I need a refund on my fan"
    assert evidence(phrase, "fan", terms) == dict(channel="covered", hold=None)
    for item in (None, "other", "an"):
        assert evidence(phrase, item, terms)["hold"]
    assert evidence("风扇不转了再给我订一台我想退款", "风扇", terms)["hold"] == "another_clause"
    assert evidence("The box is empty we need a refund", None, terms)["hold"]


def test_selection_balances_the_least_supported_script(terms):
    cfg = settings()
    assert len(terms) > 40000 and len(inputs()) == 4
    board = cfg["board"]["full"]
    assert cfg["selected"] == "paired"
    assert board["paired"]["screened"] == dict(pos=432, neg=1320, keep=255, wrong=0)
    assert board["joint"]["screened"]["keep"] > 255
    for mode, count in (("without_table", 203), ("pooled", 245)):
        assert cfg["board"][mode]["paired"]["screened"]["keep"] == count
    obj = read(MODEL)
    invalid = deepcopy(obj)
    invalid["heads"]["paired"]["b"] = float("nan")
    with pytest.raises(ValueError):
        load(invalid)
    with pytest.raises(ValueError):
        load(obj)["paired"].score({}, [True] + [0.0] * 1023, "free")


def test_old_distractions_are_never_offered_a_form():
    _, rows, records, lengths = source()
    agent = Scoped(Origin.CUSTOMER, catalog=catalog())
    for key in ("RGZ009-11", "RGZ014-11", "RGE014-11"):
        assert records[key]["action"] == "ask"
        d = observe(agent, rows[key], lengths[key], records[key])
        assert d["action"] == "review" and d["calls"] == 1 and "question" not in d
        assert d["contrast"]["initial"]["action"] == "ask"
