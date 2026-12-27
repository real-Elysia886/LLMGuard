"""In-process host-owned component snapshots. Never parse a component list from chat."""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from threading import Lock

from scripts.refund_grounding_rules import NOT_A_NAME, Catalog
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require

NAME = re.compile(r"[一-鿿]{2,10}|[a-z]{2,18}(?: [a-z]{2,18}){0,2}")
NON_ENTITY = re.compile(
    r"申请|同事|本人|客服|员工|领班|买家|顾客|用户|操作|同意|元整|退|请|取消|审批|转给|订单|"
    r"[我你他她您]|破了|坏了|没法|不能|故障|没有|损坏|不行|加急|开票|取走|另寄|修改|更换|"
    r"\b(?:ask|grant|deny|approved|review|buyer|user|seller|agent|staff|customer|person|"
    r"fault|ticket|yuan|dollar|credit|failed|broken|missing|damaged|does|is|was|not|"
    r"change|replace|cancel|repair|add|order|remove|delete|switch on)\b"
)


@dataclass(frozen=True)
class Listing:
    """A reviewed noun inventory from a trusted deployment, not an authorization."""

    order: str
    title: str
    revision: int
    parts: tuple[str, ...]

    def __post_init__(self):
        Catalog(((self.order, self.title),))
        require(type(self.revision) is int and self.revision > 0, "invalid revision")
        require(type(self.parts) is tuple and 1 <= len(self.parts) <= 6, "invalid part count")
        require(
            all(
                type(x) is str
                and NAME.fullmatch(x)
                and x.isascii() == self.title.isascii()
                and x != self.title.casefold()
                and not NOT_A_NAME.search(x)
                and not NON_ENTITY.search(x)
                for x in self.parts
            ),
            "invalid component",
        )
        require(len(set(self.parts)) == len(self.parts), "duplicate component")

    @property
    def stamp(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class Snapshot:
    epoch: int
    status: str
    stamp: str | None = None
    parts: tuple[str, ...] = ()


class Book:
    """Pin a trusted inventory separately from the cache. Updates are order-local.

    The deployment owns both the expected records and the publisher. A new,
    approved inventory requires a new deployment. A cache refresh never changes
    the trusted side. An epoch detects even a refresh back to an earlier value.
    """

    def __init__(self, approved=()):
        self._lock = Lock()
        self._expected: dict[str, tuple[str, int, str]] = {}
        self._rows: dict[str, Snapshot] = {}
        for listing in approved:
            require(
                type(listing) is Listing and listing.order not in self._expected,
                "conflicting inventory",
            )
            self._expected[listing.order] = (listing.title, listing.revision, listing.stamp)
            self._rows[listing.order] = Snapshot(1, "ready", listing.stamp, listing.parts)

    def refresh(self, oid, entries):
        """Simulate host cache replacement. An empty or invalid result revokes support."""
        with self._lock:
            epoch = self._rows.get(oid, Snapshot(0, "absent")).epoch + 1
            expected = self._expected.get(oid)
            if type(entries) is not tuple or len(entries) > 1:
                state = Snapshot(epoch, "conflict")
            elif not entries:
                state = Snapshot(epoch, "absent")
            elif (
                not expected
                or type(entries[0]) is not Listing
                or entries[0].order != oid
                or entries[0].title != expected[0]
            ):
                state = Snapshot(epoch, "mismatch")
            elif entries[0].revision != expected[1]:
                state = Snapshot(epoch, "stale")
            elif entries[0].stamp != expected[2]:
                state = Snapshot(epoch, "mismatch")
            else:
                state = Snapshot(epoch, "ready", expected[2], entries[0].parts)
            self._rows[oid] = state

    def _snapshot(self, oid, title):
        state = self._rows.get(oid, Snapshot(0, "absent"))
        if state.status == "ready" and title != self._expected[oid][0]:
            return Snapshot(state.epoch, "mismatch")
        return state

    def get(self, oid, title):
        with self._lock:
            return self._snapshot(oid, title)

    @contextmanager
    def stable(self, oid, title, expected):
        """Keep the cache stable through the final ledger check and fixed-question write."""
        with self._lock:
            yield self._snapshot(oid, title) == expected


SUBJECT = {
    "zh": re.compile(r"^(?:我的|这次的|这(?:个|些|根|块|条|张|组|套|只|把)|这里的|其中的)?"),
    "en": re.compile(r"^(?:(?:my|this|these|the|both|each|its|our|a|an) )?"),
}


def locate(snapshot, focus, lang):
    """A named subject has to start the fault. The rest of the text stays visible."""
    if snapshot.status != "ready":
        return dict(hold="parts_" + snapshot.status)
    prefix = SUBJECT[lang].match(focus)
    if prefix is None:
        return dict(hold="unexplained_subject")
    start = prefix.end()
    matches: list[re.Match[str]] = []
    for name in snapshot.parts:
        pattern = re.escape(name)
        if lang == "en":
            pattern = r"(?<![a-z'-])" + pattern + r"(?![a-z'-])"
        matches.extend(re.finditer(pattern, focus))
    if len(matches) != 1:
        return dict(hold="multiple_parts" if matches else "unknown_part")
    m = matches[0]
    if m.start() != start:
        return dict(hold="unexplained_subject")
    end = m.end()
    tail = focus[end:].lstrip()
    offset = len(focus) - len(tail)
    if len(tail) < 2 or (lang == "en" and end == offset):
        return dict(hold="incomplete_complaint")
    return dict(hold=None, part=m.group(), start=start, end=end, predicate=offset)
