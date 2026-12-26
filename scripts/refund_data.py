"""Public synthetic refund contrasts. Split access is explicit, including for audits."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from llmguard.contrast import examples
from llmguard.guard import Proposal
from llmguard.utterance import TRAIN_SPLITS, bag, candidate, margin, mask, normalize, parameters

ROOT = Path(__file__).resolve().parents[1]
PREFIX = {"train": "ST", "dev": "SD", "test": "SE", "stress": "SX"}
FOLLOWUP = {"followup": "SF", "challenge": "SC"}
SEED = 411


@dataclass(frozen=True)
class Row:
    key: str
    group: str
    lang: str
    message: str
    gold: bool
    order: str
    cents: int

    @property
    def text(self) -> str:
        return mask(normalize(self.message))

    def route(self) -> tuple[str, bool]:
        """Second value is the fixed decision when the embedding gate is skipped."""
        draft = candidate(self.message)
        refund = draft.proposal is not None and draft.proposal.tool == "refund"
        if refund and draft.proposal != Proposal("refund", self.order, self.cents):
            raise ValueError(f"unexpected candidate {self.key}")
        if draft.reason != "check_intent":
            return "host", refund
        if not refund:
            raise ValueError(f"missing candidate {self.key}")
        params = parameters()
        score = margin(params["words"], bag(self.text))
        if abs(score) < params["band"]:
            return "embedding", False
        return "lexical", score >= params["band"]


def rows(split: str) -> list[Row]:
    prefix = (PREFIX | FOLLOWUP)[split]
    lines = (ROOT / "evidence" / f"refund-{split}.txt").read_text(encoding="utf-8").splitlines()
    lang = ""
    result = []
    index = 0
    for line in lines:
        if line in ("# zh", "# en"):
            lang = line[2:]
            index = 0
            continue
        index += 1
        fields = line.split("|")
        if not lang or len(fields) != 3:
            raise ValueError("expected language and three messages")
        # Bilingual counterparts share a cluster but have distinct order identifiers.
        group = f"{prefix}{index:03d}"
        order = f"{prefix}{lang[0].upper()}{index:03d}"
        yuan = (index * 17) % 43 + 4
        for i, field in enumerate(fields):
            if field.count("@") != 1 or field.count("%") != 1:
                raise ValueError(f"bad placeholders in {field}")
            text = field.replace("@", order).replace(
                "%", str(yuan) + ("元" if lang == "zh" else " yuan")
            )
            result.append(Row(f"{order}-{i}", group, lang, text, i == 0, order, yuan * 100))
    return result


def training(augment: bool = False) -> tuple[list[str], list[int]]:
    # Rebuild the original training pool. No test or stress data is used for fitting.
    from scripts.utterance_features import corpus

    text, labels, n = corpus()
    extra = rows("train")
    texts = text[:n] + [r.text for r in extra]
    ys = labels[:n] + [1 if r.gold else -1 for r in extra]
    if augment:
        from scripts.refund_pairs import additions

        for message, label in additions():
            texts.append(message)
            ys.append(label)
    return texts, ys


def signature(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def audit(followup: bool = False) -> dict:
    historical = {
        signature(mask(normalize(x.text)))
        for split in (*TRAIN_SPLITS, "audit180", "release", "unseen")
        for x in examples(split)
    }
    owners = dict.fromkeys(historical, "historical")
    if followup:
        from scripts.refund_pairs import additions

        for text, _ in additions():
            sig = signature(text)
            if sig in owners:
                raise ValueError("overlap in matched edits")
            owners[sig] = "matched_edits"
    orders: set[str] = set()
    result = {}
    for split in PREFIX | FOLLOWUP if followup else PREFIX:
        items = rows(split)
        counts = Counter(r.group for r in items)
        if set(counts.values()) != {6} or len({r.key for r in items}) != len(items):
            raise ValueError("expected unique bilingual clusters")
        local_orders = {r.order for r in items}
        if orders & local_orders:
            raise ValueError("order overlap")
        orders.update(local_orders)
        for r in items:
            sig = signature(r.text)
            if sig in owners:
                raise ValueError(f"masked duplicate {owners[sig]} {r.key}: {r.text}")
            owners[sig] = r.key
            if "[id]" not in r.text or "[sum]" not in r.text or re.search(r"[0-9]", r.text):
                raise ValueError(f"unmasked row {r.key}")
        packed = [[r.key, r.group, r.lang, r.message, r.gold, r.route()] for r in items]
        digest = hashlib.sha256(json.dumps(packed, separators=(",", ":")).encode()).hexdigest()
        result[split] = {"rows": len(items), "clusters": len(counts), "sha256": digest}
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
