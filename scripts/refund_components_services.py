"""A versioned host inventory, fixed before writing any novel test messages."""

from __future__ import annotations

from dataclasses import dataclass, replace

from scripts.refund_components_book import Book, Listing
from scripts.refund_components_context import BANK3
from scripts.refund_components_polarity import PAIRS
from scripts.refund_components_source import BANK, FOLDER
from scripts.refund_grounding_rules import Catalog
from scripts.refund_shift_eval import require
from scripts.refund_span_data import FAULTS, LAST, LENGTHS, OLD, PREVIOUS, PRIOR, TOPIC

SERVICES = FOLDER / "services.txt"
COUNT = 48
FAMILIES = ("home", "rental", "digital", "craft")
CONFIGS = ("ready", "absent", "stale", "mismatch", "conflict", "paraphrased", "expanded")
REVISION = 3
PRIOR_TEXT = (
    *OLD,
    PREVIOUS,
    LAST,
    PRIOR,
    TOPIC,
    FAULTS,
    LENGTHS,
    BANK,
    PAIRS,
    BANK3,
    FOLDER / "challenge.txt",
    FOLDER / "development.txt",
)


@dataclass(frozen=True)
class Service:
    number: int
    family: str
    lang: str
    title: str
    primary: str
    secondary: str
    alias: str

    @property
    def order(self):
        return f"CP{self.lang[0].upper()}{self.number:03d}"

    def listing(self, mode="ready"):
        parts = {
            "ready": (self.primary, self.secondary),
            "paraphrased": (self.alias, self.secondary),
            "expanded": (self.primary, self.secondary, self.alias),
        }
        return Listing(self.order, self.title, REVISION, parts[mode])


def services():
    lines = SERVICES.read_text(encoding="utf8").splitlines()
    require(len(lines) == COUNT + 1 and lines[0].startswith("# 业务|"), "service count")
    items = []
    for i, line in enumerate(lines[1:], 1):
        cols = line.split("|")
        require(
            len(cols) == 8 and all(c and c.strip() == c for c in cols), "service fields " + str(i)
        )
        for j, lang in enumerate(("zh", "en")):
            s = Service(i, FAMILIES[(i - 1) // 12], lang, *cols[j::2])
            try:
                s.listing("expanded")
            except ValueError as exc:
                raise ValueError("service " + s.order) from exc
            items.append(s)
    return tuple(items)


def catalog():
    return Catalog(tuple((s.order, s.title) for s in services()))


def book(mode="ready"):
    require(mode in CONFIGS, "unknown configuration")
    if mode == "absent":
        return Book()
    listings = tuple(
        s.listing(mode if mode in ("expanded", "paraphrased") else "ready") for s in services()
    )
    b = Book(listings)
    if mode in ("stale", "mismatch", "conflict"):
        for i, r in enumerate(listings):
            other = listings[i - 2]
            entries = {
                "stale": (replace(r, revision=r.revision - 1),),
                "mismatch": (other,),
                "conflict": (r, other),
            }
            b.refresh(r.order, entries[mode])
    return b


def audit():
    sources = " ".join(p.read_text(encoding="utf8").casefold() for p in PRIOR_TEXT)
    items = services()
    names = {s.title.casefold() for s in items}
    require(len(names) == COUNT * 2, "repeated title")
    seen = [t for t in sorted(names) if t in sources]
    require(not seen, "older title " + repr(seen))
    for i, s in enumerate(items):
        parts = s.listing("expanded").parts
        require(not any(x != y and x in y for x in parts for y in parts), "nested names " + s.order)
        require(not any(x in s.title or s.title in x for x in parts), "title overlap " + s.order)
        require(
            not any(
                x in y or y in x for x in parts for y in items[i - 2].listing("expanded").parts
            ),
            "overlapping neighbour " + s.order,
        )
    return {
        k: [s.order for s in items if getattr(s, k) in sources]
        for k in ("primary", "secondary", "alias")
    }


if __name__ == "__main__":
    print(audit())
