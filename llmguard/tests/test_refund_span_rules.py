"""The marked span is evidence for restating. No money, actor or quote can be stripped out."""

import pytest

from scripts.refund_contrast_lexicon import lookup
from scripts.refund_span import valid
from scripts.refund_span_features import local, support
from scripts.refund_span_fit import good_vector
from scripts.refund_span_rules import BOUNDARY, folded, partition, slot_text


@pytest.fixture(scope="module")
def table():
    return lookup()


@pytest.mark.parametrize(
    "s,expected,sequence",
    [
        ("雾气总是散不掉，请退我AB123的31元。", "雾气总是散不掉", "fault request"),
        ("请把AB123的31元退给我。雾气总是散不掉。", "雾气总是散不掉", "request fault"),
        (
            "订单AB123是我付的，雾气总是散不掉，麻烦退我31元。",
            "雾气总是散不掉",
            "owner fault request",
        ),
        (
            "I paid for the boat trip. The fog was too thick. Please refund 31 yuan on order AB123.",
            "the fog was too thick",
            "owner fault request",
        ),
        (
            "The boat trip was a mess. Can I get my 31 yuan back for AB123?",
            "was a mess",
            "fault request",
        ),
        (
            "The map was empty, so can you refund me 31 yuan on AB123?",
            "the map was empty",
            "fault request",
        ),
        (
            "My booking was too short. I want my money back, 31 yuan on order AB123.",
            "my booking was too short",
            "fault request details",
        ),
        (
            "The tray was dirty 我要求退款. Please refund me 31 yuan on AB123.",
            "the tray was dirty",
            "fault request request",
        ),
        (
            "雾气总是散不掉 I want my money back。请给AB123退款31元。",
            "雾气总是散不掉",
            "fault request request",
        ),
        (
            "I want a refund for the boat trip. Please refund 31 yuan on order AB123.",
            "",
            "request request",
        ),
    ],
)
def test_no_missing_characters(s, expected, sequence, table):
    note, focus = partition(s, "boat trip")
    redacted, hits = slot_text(s, "boat trip")
    text = folded(redacted)
    assert not note["hold"] and focus == expected and support(focus, table) is None
    assert note["catalog"] == ("matched" if hits else "unmentioned")
    assert " ".join(p["role"] for p in note["segments"]) == sequence
    start = 0
    for piece in note["segments"]:
        assert start <= piece["start"] < piece["end"] <= len(text)
        assert BOUNDARY.fullmatch(text[start : piece["start"]])
        if piece["role"] == "fault":
            assert text[piece["focus"] : piece["end"]] == expected
        start = piece["end"]
    assert BOUNDARY.fullmatch(text[start:])
    assert len(local(focus, table)) == 167


@pytest.mark.parametrize(
    "s",
    [
        "把台灯关了我想退款。请给AB123退款31元。",
        "静音一小时我需要退钱。请给AB123退款31元。",
        "关掉插头请给我退费。请给AB123退款31元。",
        "同事想退款。请给AB123退款31元。",
        "投影太暗了，另开个收据。请给AB123退款31元。",
        "雾气总是散不掉，请退我AB123的31元。还要包船。",
        "雾气总是散不掉，把AB123的31元退还给船长。",
        "雾气总是散不掉，订单AB123的31元退给我。算了。",
        "雾气总是散不掉，请退我AB123的31元。只有下周能补上才退。",
        "雾气总是散不掉，订单AB123的31元退款进度呢？",
        "雾气总是散不掉，请退我AB123的31元。CD234也一样。",
        "雾气总是散不掉，请退我AB123的31元。再加3元。",
        "The trip was too short. Refund 31 yuan for order AB123 to the captain.",
        "The boat trip was too short. Please refund 31 yuan on order AB123. Hang on, I changed my mind.",
        "The boat trip was too short. Please refund 31 yuan on order AB123. Book a replacement.",
        "The boat trip was too short. Please refund 31 yuan for order AB123 if the skipper agrees.",
        "The trip was too short. Please refund 31 yuan for order AB123. Have they processed this?",
        "What refund can I get on AB123 for 31 yuan? I paid for the boat trip.",
        "I paid for the boat trip. What refund can I get on AB123 for 31 yuan?",
        "I placed order AB123. Please refund my 31 yuan. I doubt it is right.",
        "Please refund me 31 yuan for AB123. The lamp is broken but I am not the one asking.",
        "雾灯坏了，我不确定，帮AB123退我31元。",
        "The form says the trip was too short. Please refund 31 yuan on AB123.",
        "The boat trip was too short. Please refund my boat trip fee of 31 yuan on AB123.",
        "The deck was wet. Please refund 31 yuan on AB123. The light was dim.",
        "The deck was wet? Please refund 31 yuan on AB123.",
        "The deck was wet, I want to send my refund to Sam. Refund 31 yuan on AB123.",
        "The deck was wet, renew the booking please. Refund 31 yuan on AB123.",
        "The deck was wet. Please refund the 31 yuan on AB123. Stop.",
        "“The deck was wet. Please refund the 31 yuan on AB123.”",
        *[
            f"雾气太重了{t}，请退我AB123的31元。"
            for t in [
                "#",
                "[sum]",
                "[item]",
                "[id]",
                "［id］",
                "\u200b",
                "\u202e",
                "\0",
                "\n",
                "۵",
                "💳",
            ]
        ],
        "",
        " " * 30,
        None,
        {},
        True,
        "很" * 361,
    ],
)
def test_full_message_holds(s):
    note, focus = partition(s, "boat trip")
    assert note["hold"] and focus is None


def test_catalog_is_optional_and_literal():
    m = "I paid for the boat trip. The fog was too thick. Please refund 31 yuan on order AB123."
    assert partition(m, None)[0]["hold"]
    assert partition(m, "boat")[0]["hold"]
    assert partition(m, "BOAT TRIP")[0]["catalog"] == "matched"
    n = "The map was empty, so can you refund me 31 yuan on AB123?"
    assert partition(n, None)[0]["catalog"] == "absent"
    assert partition(n, "boat trip")[0]["catalog"] == "unmentioned"
    assert partition(n, None)[1] == partition(n, "boat trip")[1]


@pytest.mark.parametrize(
    "candidate",
    [
        None,
        [],
        [151643],
        [True, 151643],
        [1, True],
        [151643, 151643],
        [151644, 151643],
        [1, 0],
        [0] * 128 + [151643],
        [-1, 151643],
        [1.5, 151643],
        (1, 151643),
    ],
)
def test_incomplete_sequence(candidate):
    assert not valid(candidate)
    assert valid([0] * 127 + [151643])


@pytest.mark.parametrize(
    "vector",
    [
        [0] * 1024,
        [1] * 1024,
        [1] + [0] * 1022,
        [1] + [0] * 1024,
        [True] + [0] * 1023,
        [float("inf")] + [0] * 1023,
        [float("nan")] + [0] * 1023,
        ["1"] + [0] * 1023,
        {"action": "propose", "amount": 3100},
        None,
    ],
)
def test_no_model_side_action(vector):
    assert not good_vector(vector)
    assert good_vector([1] + [0] * 1023)
