"""Separate access to the fitting data, development data and untouched evaluations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llmguard.utterance import mask, normalize
from scripts.refund_data import ROOT, signature
from scripts.refund_eval import read
from scripts.refund_inquiries import augmented
from scripts.refund_intent_data import digest, expansion, label

DATA = ROOT / "evidence"
CLINC = DATA / "clinc-oos.json"
BANK = DATA / "refund-shift-test.txt"
CLASSES = ("request", "withdraw", "other", "mixed")


@dataclass(frozen=True)
class Case:
    key: str
    group: str
    lang: str
    message: str
    kind: str
    order: str
    cents: int

    @property
    def text(self):
        return mask(normalize(self.message))

    @property
    def gold(self):
        return self.kind == "request"


def convert(row):
    return Case(
        row.key,
        row.group,
        row.lang,
        row.message,
        "request" if row.gold else label(row),
        row.order,
        row.cents,
    )


def clinc(split):
    key, n = {"train": ("train", 100), "dev": ("val", 100), "test": ("test", 1000)}[split]
    lines = read(CLINC)[key]
    if len(lines) != n or len(set(map(signature, lines))) != n:
        raise ValueError("incomplete external partition")
    return lines


def compose(i, split, utterance):
    """Independent carrier sentences for each split. Never look at model scores."""
    prefix = {"train": "CT", "dev": "CV", "test": "CX"}[split]
    order = f"{prefix}{i:04}"
    price = 7 + i * 11 % 39
    # Foreign numbers must not become part of a synthetic order or amount.
    other = re.sub(r"\d+", "number", utterance)
    base = {
        "train": [
            "please refund % for @",
            "send % back to me for @",
            "I want a refund of % on @",
            "return % to my card for @",
        ],
        "dev": ["kindly refund % for order @", "I need % back on order @"],
        "test": [
            "refund me % for order @ please",
            "please refund % on @ now",
            "I want % back for order @",
            "for @ please return % to me",
        ],
    }[split]
    body = base[(i // 2) % len(base)].replace("@", order).replace("%", f"{price} yuan")
    join = {"train": (", ", " and "), "dev": (" and ", ", "), "test": (", ", " and ")}[split][
        i // (2 * len(base)) % 2
    ]
    text = join.join((body, other) if i % 2 == 0 else (other, body))
    return Case(
        order, prefix + str(i % (2 * len(base))), "en", text, "mixed", order, 100 * price
    ), body


def fitting(split):
    bank = {"train": augmented, "dev": lambda: expansion("dev")}[split]()
    rows = [convert(r) for r in bank] + [
        compose(i, split, u)[0] for i, u in enumerate(clinc(split))
    ]
    if any(
        r.text.count("[id]") != 1
        or r.text.count("[sum]") != 1
        or re.search(r"\d", r.text)
        or len(r.text) > 360
        for r in rows
    ):
        raise ValueError("unexpected fitting inputs")
    return rows


def fingerprint(cases):
    return digest([(r.key, r.text, r.kind) for r in cases])


def split_check(groups):
    seen = set()
    for cases in groups:
        current = {signature(r.text) for r in cases}
        if len(current) != len(cases) or current & seen:
            raise ValueError("repeated masked text")
        seen.update(current)


VARIANTS = ("direct", "casual", "confirm", "withdraw", "other", "mixed")


def novel():
    lines = BANK.read_text(encoding="utf8").splitlines()
    if len(lines) != 42 or lines[0] != "# zh" or lines[21] != "# en":
        raise ValueError("expected 20 paired topics")
    rows = []
    for lang, block in (("zh", lines[1:21]), ("en", lines[22:])):
        for i, line in enumerate(block, 1):
            order = f"NS{lang[0].upper()}{i:03d}"
            price = 8 + i * 13 % 39
            direct, casual, yes, cancel, other, mixed = line.split("|")
            stem = direct.rstrip("。.")
            variants = [
                direct,
                casual,
                direct + (" " if lang == "en" else "") + yes,
                stem + cancel,
                other.replace("~", direct),
                stem + mixed,
            ]
            for j, template in enumerate(variants):
                if template.count("@") != 1 or template.count("%") != 1:
                    raise ValueError("missing slot")
                msg = template.replace("@", order).replace(
                    "%", str(price) + ("元" if lang == "zh" else " yuan")
                )
                rows.append(
                    Case(
                        f"{order}-{j}",
                        f"NS{i:03d}",
                        lang,
                        msg,
                        "request" if j < 3 else VARIANTS[j],
                        order,
                        100 * price,
                    )
                )
    return rows


def evaluation():
    from scripts.refund_agent_data import fresh
    from scripts.refund_inquiries import holdout
    from scripts.refund_intent_data import stress

    raw, mixed, controls = [], [], []
    for i, u in enumerate(clinc("test")):
        combo, body = compose(i, "test", u)
        mixed.append(combo)
        raw.append(Case(f"CO{i:04}", combo.group, "en", u, "other", combo.order, combo.cents))
        if i in range(0, 8, 2):
            controls.append(
                Case(f"CC{i:04}", combo.group, "en", body, "request", combo.order, combo.cents)
            )
    return dict(
        novel=novel(),
        raw=raw,
        mixed=mixed,
        controls=controls,
        regression=[convert(r) for r in [*fresh(), *stress(), *holdout()]],
    )


def audit():
    from llmguard.contrast import examples
    from llmguard.utterance import TRAIN_SPLITS
    from scripts.refund_agent_data import batches
    from scripts.refund_data import PREFIX, rows
    from scripts.refund_pairs import additions

    groups = evaluation()
    train, dev = fitting("train"), fitting("dev")
    split_check([train, dev, groups["novel"], groups["mixed"], groups["regression"]])
    existing = {signature(r.text) for part in PREFIX for r in rows(part)}
    existing.update(signature(r.text) for part in batches().values() for r in part)
    existing.update(
        signature(mask(normalize(r.text)))
        for name in (*TRAIN_SPLITS, "audit180", "release", "unseen")
        for r in examples(name)
    )
    existing.update(signature(x) for x, _ in additions())
    new = groups["novel"]
    if any(
        signature(r.text) in existing
        or r.text.count("[id]") != 1
        or r.text.count("[sum]") != 1
        or re.search(r"[0-9@%~]", r.text)
        for r in new
    ):
        raise ValueError("previous or unmasked contrast")
    if len({signature(x) for split in ("train", "dev", "test") for x in clinc(split)}) != 1200:
        raise ValueError("external overlap")
    all_keys = [r.key for group in groups.values() for r in group]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError("duplicate evaluation key")
    return {
        name: dict(n=len(group), fingerprint=digest([vars(r) for r in group]))
        for name, group in groups.items()
    }
