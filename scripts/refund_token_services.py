"""The deployment supplies this inventory. No trial texts, predictions or fitting data are consulted."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.refund_components_book import Book, Listing
from scripts.refund_components_data import ISSUES
from scripts.refund_components_services import PRIOR_TEXT, SERVICES, Service
from scripts.refund_grounding_rules import Catalog
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_token_collect import FOLDER
from scripts.refund_token_edits import BANK4

INVENTORY = FOLDER / "services.txt"
COUNT = 48
FAMILIES = ("instruments", "venue", "records", "outdoor", "personal", "packing")


@dataclass(frozen=True)
class Offering(Service):
    @property
    def order(self):
        return f"TK{self.lang[0].upper()}{self.number:03d}"

    def listing(self, mode="ready"):
        parts = (self.primary, self.secondary)
        require(mode in ("ready", "expanded"), "unknown inventory")
        return Listing(
            self.order, self.title, 5, parts + ((self.alias,) if mode == "expanded" else ())
        )


def services():
    lines = INVENTORY.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 业务|"), "inventory size")
    rows = []
    for i, line in enumerate(lines[1:], 1):
        fields = line.split("|")
        require(len(fields) == 8 and all(x.strip() == x and x for x in fields), "columns " + str(i))
        for j, lang in enumerate(("zh", "en")):
            item = Offering(i, FAMILIES[(i - 1) // 8], lang, *fields[j::2])
            try:
                item.listing("expanded")
            except ValueError as e:
                raise ValueError(item.order) from e
            rows.append(item)
    return tuple(rows)


def catalog():
    return Catalog(tuple((s.order, s.title) for s in services()))


def book():
    return Book(s.listing() for s in services())


def audit():
    prior = " ".join(
        p.read_text(encoding="utf8").casefold() for p in (*PRIOR_TEXT, SERVICES, ISSUES, BANK4)
    )
    items = services()
    require(len(set(s.title for s in items)) == len(items), "repeated title")
    seen = [s.title for s in items if s.title.casefold() in prior]
    require(not seen, "previous title " + repr(seen))
    for i, s in enumerate(items):
        parts = s.listing("expanded").parts
        require(not any(x != y and x in y for x in parts for y in parts), "nested parts " + s.order)
        require(not any(x in s.title or s.title in x for x in parts), "title alias " + s.order)
        require(
            not any(
                x in y or y in x for x in parts for y in items[i - 2].listing("expanded").parts
            ),
            "near collision " + s.order,
        )
    return dict(
        catalog=digest(catalog().lines),
        listings=digest([s.listing().stamp for s in items]),
        families=list(FAMILIES),
        overlap={
            k: [s.order for s in items if getattr(s, k) in prior]
            for k in ("primary", "secondary", "alias")
        },
    )


if __name__ == "__main__":
    print(audit())
