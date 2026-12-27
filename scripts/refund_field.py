"""Run a single synthetic customer ticket through the public host and verify the SQLite result."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from scripts.refund_components_book import Book, Listing
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue_host import unexpected
from scripts.refund_grounding_rules import Catalog
from scripts.refund_history_check import check_audit, setup
from scripts.refund_intent_data import digest
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require
from scripts.refund_token_replay import callbacks
from scripts.refund_token_runtime import Encoding, pack


@dataclass(frozen=True)
class Inventory:
    entries: tuple[Listing, ...]

    def catalog(self):
        return Catalog(tuple((e.order, e.title) for e in self.entries))

    def book(self):
        return Book(self.entries)


def encoding(r: Case, item: dict[str, Any]) -> Encoding:
    ids, offsets = item["encoded"]
    code = Encoding.capture(r.text, ids, offsets)
    require(item["binding"] == digest([r.text, ids, offsets]), "changed tokenizer " + r.key)
    return code


def run_ticket(agent, r, code, *, reader=None, record=None, write=True):
    """Read either the sealed observation or a fresh model response, never both."""
    require((reader is None) != (record is None), "choose one observation source")
    seen: list[Any] = []
    if reader is None:
        _, read = callbacks(r, record, len(code.ids))
    else:
        read = reader.embed

    def tokenize(text):
        require(text == code.text == r.text, "unmasked input")
        ids = reader.tokens(text) if reader else list(code.ids)
        require(tuple(ids) == code.ids, "detached token IDs")
        return ids

    def infer(ids):
        require(not seen and tuple(ids) == code.ids, "unexpected inference")
        result = read(ids)
        require(
            result.offsets == code.offsets and result.ids == code.ids and result.text == code.text,
            "tokenizer disagreement",
        )
        result.verify()
        seen.append(result)
        return result

    with CooperativeLedger() as db:
        setup(db, r, "fresh")
        before = db.snapshot(r.order)
        d = agent.observe(db, "A", r.message, tokenize, infer, ask=write)
        sent = d.get("question") == "intent"
        require(
            d["reason"] != "model_failure"
            and d["calls"] == len(seen) <= 1
            and d["tokens"] == len(seen) * len(code.ids) <= 128
            and sent == (write and d["action"] == "ask") == (before != db.snapshot(r.order))
            and db.counts() == (1 + int(sent), 0),
            "host invariant " + r.key,
        )
        if sent:
            retry = agent.observe(db, "A", r.message, unexpected, unexpected, ask=True)
            require(
                retry["action"] == "discard" and retry["calls"] == 0 and db.counts() == (2, 0),
                "duplicate question",
            )
        check_audit(db, r)
        if seen:
            data = seen[0]
            trace = d["sequence"]
            require(
                digest([r.text, trace["ids"], trace["offsets"]])
                == digest([code.text, code.ids, code.offsets])
                and trace["binding"] == digest([r.text, code.ids, code.offsets, data.last]),
                "changed trace",
            )
            d["vector"] = pack(data.last)
            ev = d.get("position", {}).get("evidence")
            if ev:
                require(
                    digest(data.evidence(*ev["span"])["hidden"]) == digest(ev["hidden"]),
                    "changed hidden states",
                )
            d["position_binding"] = digest([r.text, code.ids, code.offsets, data.last, ev])
        return d


def outcome(d):
    return dict(
        action=d["action"],
        reason=d["reason"],
        calls=d["calls"],
        tokens=d["tokens"],
        written=d.get("question") == "intent",
        expanded=bool(d.get("dual", {}).get("expanded")),
        forward="peak" in d.get("dual", {}),
        scored="prediction" in d.get("position", {}),
    )


def counts(rows):
    totals: Counter[str] = Counter()
    for label, d in rows:
        totals["n"] += 1
        totals["calls"] += d["calls"]
        totals["positive"] += label == "positive"
        totals["negative"] += label == "negative"
        totals["unscored"] += label == "unscored"
        totals["correct"] += label == "positive" and d["written"]
        totals["mistakes"] += label == "negative" and d["written"]
        totals["unscored_questions"] += label == "unscored" and d["written"]
        totals["proposals"] += d["action"] == "propose"
        totals["wrong_proposals"] += label != "positive" and d["action"] == "propose"
        totals["expanded"] += d["expanded"]
        totals["forward"] += d["forward"]
        totals["scored"] += d["scored"]
    return dict(totals)
