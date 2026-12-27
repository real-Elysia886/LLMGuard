"""Only the trusted host can bind an item to a named, current service part."""

from dataclasses import replace

import pytest

from scripts.refund_components_book import Book, Listing, locate


@pytest.fixture
def row():
    return Listing("TTZ012", "雨伞养护", 8, ("骨架", "锁扣"))


@pytest.mark.parametrize(
    "parts",
    [
        (),
        ("骨架", "骨架"),
        ["骨架"],
        ("给我退款",),
        ("员工",),
        ("订单",),
        ("骨架破了",),
        ("999元",),
        ("[id]",),
        ("x",),
        ("雨伞养护",),
        ("handle",),
        ("骨架\n",),
        ("骨架", "锁扣", "把手", "手绳", "外套", "外层", "下摆"),
    ],
)
def test_invalid_part_source(row, parts):
    with pytest.raises(ValueError):
        replace(row, parts=parts)


@pytest.mark.parametrize("rev", [None, 0, False, True, 0.1, -1, "8"])
def test_revision_type(row, rev):
    with pytest.raises(ValueError):
        replace(row, revision=rev)


@pytest.mark.parametrize(
    "part",
    [
        "staff",
        "activate refund",
        "account",
        "buyer",
        "please",
        "order",
        "REAR",
        "lock  catch",
        "an item was broken",
    ],
)
def test_invalid_english_source(part):
    with pytest.raises(ValueError):
        Listing("TTE012", "umbrella care", 8, (part,))


def test_only_one_approved_revision(row):
    with pytest.raises(ValueError):
        Book([row, row])
    with pytest.raises(ValueError):
        Book([row, replace(row, revision=1)])
    assert Book().get(row.order, row.title).status == "absent"


def test_untrusted_cache_cannot_publish_a_new_approval(row):
    book = Book([row])

    def read():
        return book.get(row.order, row.title)

    initial = read()
    assert initial.status == "ready" and initial.parts == row.parts and initial.stamp == row.stamp
    assert book.get(row.order, None).status == book.get(row.order, "雨伞定制").status == "mismatch"
    for entries, expect in (
        ((), "absent"),
        ((row, row), "conflict"),
        ([row], "conflict"),
        ((None,), "mismatch"),
        ((replace(row, revision=7),), "stale"),
        ((replace(row, revision=9),), "stale"),
        ((replace(row, title="雨伞印花"),), "mismatch"),
        ((replace(row, order="TTZ013"),), "mismatch"),
        ((replace(row, parts=("扣环",)),), "mismatch"),
    ):
        book.refresh(row.order, entries)
        invalid = read()
        assert invalid.status == expect and not invalid.parts and not invalid.stamp
        assert locate(invalid, "骨架断了", "zh") == dict(hold="parts_" + expect)
        book.refresh(row.order, (row,))
        current = read()
        assert current.stamp == initial.stamp and current.epoch > invalid.epoch > initial.epoch
        with book.stable(row.order, row.title, initial) as ok:
            assert not ok
        initial = current
    book.refresh("TTZ019", (replace(row, order="TTZ019"),))
    assert book.get("TTZ019", row.title).status == "mismatch" and read() == initial


@pytest.mark.parametrize(
    ("focus", "reason"),
    [
        ("骨架", "incomplete_complaint"),
        ("锁扣断", "incomplete_complaint"),
        ("骨架和锁扣都断了", "multiple_parts"),
        ("锁扣旁的锁扣坏了", "multiple_parts"),
        ("另一款的骨架断了", "unexplained_subject"),
        ("伞面磨破了", "unknown_part"),
    ],
)
def test_chinese_scoped_subject(row, focus, reason):
    snap = Book([row]).get(row.order, row.title)
    assert locate(snap, focus, "zh") == dict(hold=reason)


def test_whole_words_and_exact_offsets(row):
    snap = Book([row]).get(row.order, row.title)
    assert locate(snap, "这个骨架断了", "zh") == dict(
        hold=None, part="骨架", start=2, end=4, predicate=4
    )
    item = Listing("TTE012", "umbrella care", 8, ("pin", "locking ring"))
    other = Book([item]).get(item.order, item.title)
    assert locate(other, "the locking ring keeps popping off", "en") == dict(
        hold=None, part="locking ring", start=4, end=16, predicate=17
    )
    for s in (
        "the pins are out",
        "my hairpin came loose",
        "the pin-hole broke",
        "the pin's head split",
    ):
        assert locate(other, s, "en") == dict(hold="unknown_part")
    assert locate(other, "the pin and locking ring are loose", "en") == dict(hold="multiple_parts")
