"""Separate the host's completeness and state tests. Calibrate on dev, never trial decisions."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from scripts import refund_sequence_source as dataset
from scripts.qwen_base import sha
from scripts.refund_components_state import CUES, features
from scripts.refund_contrast_lexicon import lookup
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_sequence_fit import MODEL
from scripts.refund_sequence_model import CHANNELS, MODES
from scripts.refund_shift_eval import require
from scripts.refund_span_features import PATTERNS
from scripts.refund_token_collect import validate
from scripts.refund_token_fit import MODEL as PRIOR
from scripts.refund_token_model import Heads, representation
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

POLICY = dataset.FOLDER / "policy.json"
FLOOR = 0.3
MARGIN = 0.05
MINIMUM = 0.5
CEILING = -1.0
PEAK = 1.0
# A bare assertion of possession cannot establish a fault. The context model
# still sees the complete predicate when there is a qualifying state change.
DESCRIPTION = re.compile(
    r"(?<!没)有(?!点|些|多|时候)|\b(?:has|have|had|with) (?![a-z]+(?:ed|en)\b|gone\b|been\b)"
)
TRANSITIVE = re.compile(
    r"\b([a-z]+) (?:it|them) (?!was\b|is\b|has\b|had\b|can\b|will\b|does\b)|"
    r"(?:把|将)它|(?:给|替|帮)我|(?:一点|一些|一份|一个|点儿|一遍|一下)(?:吧|啊|呀)$"
)
CONNECTIVES = frozenset(
    "as after before once while when whenever since if that until where without of on from in inside near against at with around under over above beneath through into past beside behind around".split()
)


def contract(text):
    if DESCRIPTION.search(text) and not any(
        p.search(text) for p in (CUES[3], CUES[4], CUES[5], CUES[9], PATTERNS[9])
    ):
        return "unqualified_attribute"
    if any(x.group(1) not in CONNECTIVES for x in TRANSITIVE.finditer(text)):
        return "possible_extra_request"
    return None


def witness(scores):
    return round((scores["state"] + scores["clean"]) * 0.5, 7)


def features_for_pair():
    prior = read(PRIOR)
    values = prior["development"]
    heads = Heads(prior["heads"])
    table = lookup()
    records = unpack(dataset.SOURCE, 160 * 1024**2)["records"]
    for ex in dataset.source():
        if ex.split != "dev":
            continue
        r = ex.row
        v, h = validate(records[r.key], r.text, ex.span)
        state = features(ex.tail.lower().replace("’", "'"), table)
        scores, noise = heads.scores(representation(v, h, state), h)
        require(r.key not in values, "duplicate")
        values[r.key] = dict(scores=scores, outlier=noise)
    return values


def decision(score, peak, state, threshold, *, check_tokens=True):
    if score < MINIMUM:
        return "context_uncertain"
    if check_tokens and peak >= CEILING:
        return "extra_operation"
    if state < threshold:
        return "insufficient_fault"
    return None


def calibrate():
    doc = read(MODEL)
    rows = doc["development"]
    signals = features_for_pair()
    require(rows.keys() == signals.keys(), "development keys")
    board: dict[str, dict[str, dict[str, object]]] = {}
    for mode in MODES:
        board[mode] = {}
        for lang in CHANNELS:
            admitted = {}
            for k, d in rows.items():
                result = d["predictions"][mode]
                if (
                    d["lang"] == lang
                    and not d["hold"]
                    and result["score"] >= MINIMUM
                    and max(result["tags"]) < CEILING
                ):
                    admitted[k] = witness(signals[k]["scores"])
            negatives = {k: v for k, v in admitted.items() if not rows[k]["gold"]}
            require(len(negatives) >= 5, "insufficient negative controls")
            worst = max(negatives.values())
            cut = max(FLOOR, round(worst + MARGIN, 7))
            allow = [k for k, v in admitted.items() if v >= cut]
            board[mode][lang] = dict(
                screened=len(admitted),
                negatives=len(negatives),
                cut=cut,
                limiting=[k for k, v in negatives.items() if v == worst],
                correct=sum(rows[k]["gold"] for k in allow),
                errors=sum(not rows[k]["gold"] for k in allow),
                services=len({rows[k]["service"] for k in allow if rows[k]["gold"]}),
            )
    return dict(
        schema="llmguard.sequence.agreement.v1",
        prior=sha(PRIOR),
        net=sha(MODEL),
        margin=MARGIN,
        minimum=MINIMUM,
        maximum=CEILING,
        original_peak=PEAK,
        selected="bidirectional",
        board=board,
        states={k: witness(v["scores"]) for k, v in signals.items()},
    )


def check(path=POLICY, *, write=False):
    doc = calibrate()
    if write:
        save(path, doc)
    require(digest(doc) == digest(read(path)), "operating points changed")
    return doc


class Agreement:
    def __init__(self):
        d = read(POLICY)
        require(
            d["schema"] == "llmguard.sequence.agreement.v1"
            and (d["prior"], d["net"]) == (sha(PRIOR), sha(MODEL))
            and (d["minimum"], d["maximum"], d["original_peak"], d["margin"])
            == (MINIMUM, CEILING, PEAK, MARGIN)
            and d["selected"] == "bidirectional"
            and set(d["board"]) == set(MODES)
            and all(
                set(b) == set(CHANNELS)
                and all(
                    type(s["cut"]) is float and FLOOR <= s["cut"] < 100 and s["errors"] == 0
                    for s in b.values()
                )
                for b in d["board"].values()
            ),
            "unverified agreement",
        )
        self.cuts = {
            k: {lang: b["cut"] for lang, b in rows.items()} for k, rows in d["board"].items()
        }
        self.selected = d["selected"]

    def judge(self, text, note, prediction):
        s = note["scope"]
        tail = text[s["start"] : s["end"]].lower().replace("’", "'")
        prior = note["prediction"]
        score = witness(prior["scores"])
        peak = max(prior["outlier"])
        guard = contract(tail) or ("independent_intrusion" if peak >= PEAK else None)
        decisions = {}
        for name in MODES:
            row = prediction["readouts"][name]
            cut = self.cuts[name][s["lang"]]
            args = (row["score"], max(row["tags"]), score, cut)
            why = decision(*args)
            decisions[name] = dict(
                cut=cut,
                reason=guard or why,
                without_guard=why,
                without_tokens=guard or decision(*args, check_tokens=False),
                without_witness=guard or decision(*args[:2], 0.0, 0.0),
            )
        return dict(
            state=score,
            previous_peak=peak,
            guard=guard,
            criteria=decisions,
            reason=decisions[self.selected]["reason"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=POLICY)
    a = p.parse_args()
    print(check(a.path, write=a.save)["board"])
