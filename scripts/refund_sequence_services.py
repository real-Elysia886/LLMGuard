"""Study 16. Only the deployment can supply order-local service and part names."""

from __future__ import annotations

from scripts.refund_components_book import Book, Listing
from scripts.refund_components_services import PRIOR_TEXT, SERVICES, Service
from scripts.refund_grounding_rules import Catalog
from scripts.refund_intent_data import digest
from scripts.refund_sequence_source import FOLDER, PAIRS
from scripts.refund_shift_eval import require
from scripts.refund_token_data import BANK, ISSUES
from scripts.refund_token_services import BANK4, INVENTORY

TITLES = FOLDER / "services.txt"
EARLIER = (*PRIOR_TEXT, SERVICES, ISSUES, BANK4, INVENTORY, BANK, PAIRS)
FAMILIES = ("workshop", "garden", "publishing", "travel", "pets", "equipment")
COUNT = 60


class Offering(Service):
    @property
    def order(self):
        return f"SQ{self.lang[0].upper()}{self.number:03d}"

    def listing(self, mode="ready"):
        require(mode in ("ready", "expanded"), "configuration")
        parts = (self.primary, self.secondary)
        return Listing(
            self.order, self.title, 2, parts + ((self.alias,) if mode == "expanded" else ())
        )


def services():
    lines = TITLES.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 业务|"), "catalogue")
    values = []
    for i, line in enumerate(lines[1:], 1):
        cols = line.split("|")
        require(len(cols) == 8 and all(t.strip() == t and t for t in cols), "missing name")
        for j, lang in enumerate(("zh", "en")):
            s = Offering(i, FAMILIES[(i - 1) // 10], lang, *cols[j::2])
            s.listing("expanded")
            values.append(s)
    return tuple(values)


def catalog():
    return Catalog(tuple((s.order, s.title) for s in services()))


def book():
    return Book(s.listing() for s in services())


def audit():
    prior = " ".join(p.read_text(encoding="utf8").casefold() for p in EARLIER)
    records = services()
    require(len({s.title.casefold() for s in records}) == len(records), "repeated business")
    for i, s in enumerate(records):
        require(s.title.casefold() not in prior, "old title " + s.title)
        names = s.listing("expanded").parts
        require(
            all(x not in y and x not in s.title for x in names for y in names if x != y),
            "nested name " + s.order,
        )
        require(
            not any(
                x in y or y in x for x in records[i - 2].listing("expanded").parts for y in names
            ),
            "adjacent collision " + s.order,
        )
    return dict(
        families=list(FAMILIES),
        titles=digest(catalog().lines),
        items=digest([s.listing().stamp for s in records]),
        overlap={
            name: [s.order for s in records if getattr(s, name) in prior]
            for name in ("primary", "secondary", "alias")
        },
    )


if __name__ == "__main__":
    print(audit())
