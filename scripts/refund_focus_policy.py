"""Calibrate the joint gate after host and per-position screening, using only development data."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_contrast_lexicon import lookup
from scripts.refund_eval import read
from scripts.refund_focus_model import LANGS, MODEL, Focus
from scripts.refund_intent_data import digest
from scripts.refund_sequence_agreement import CEILING, MINIMUM, features_for_pair, witness
from scripts.refund_sequence_agreement import POLICY as BASE
from scripts.refund_sequence_fit import MODEL as NET
from scripts.refund_sequence_fit import groups
from scripts.refund_sequence_source import FOLDER
from scripts.refund_shift_eval import require
from scripts.refund_token_scope import inspect_tail
from scripts.refund_transfer_data import save

POLICY = FOLDER / "focus-policy.json"
RATIOS = (0, 25, 50, 75, 100)
MARGIN = 0.05
FLOOR = 0.30
PERMITTED = (None, "possible_instruction")


def blend(contrast, state, ratio):
    return round((contrast * ratio + state * (100 - ratio)) / 100, 7)


def board(rows):
    result = {}
    for ratio in RATIOS:
        trials = {}
        for lang in LANGS:
            part = {k: r for k, r in rows.items() if r["lang"] == lang and r["eligible"]}
            scores = {k: blend(r["contrast"], r["state"], ratio) for k, r in part.items()}
            neg = {k: s for k, s in scores.items() if not part[k]["gold"]}
            require(len(neg) >= 5, "insufficient focus controls")
            cut = max(FLOOR, round(max(neg.values()) + MARGIN, 7))
            trials[lang] = dict(
                n=len(part),
                controls=len(neg),
                cut=cut,
                limiting=[k for k, s in neg.items() if s == max(neg.values())],
                correct=sum(part[k]["gold"] and s >= cut for k, s in scores.items()),
                errors=sum(s >= cut for s in neg.values()),
            )
        result[str(ratio)] = trials
    return result


def select(trials):
    def rank(ratio):
        counts = [x["correct"] for x in trials[str(ratio)].values()]
        return min(counts), sum(counts), -abs(50 - ratio)

    return max(RATIOS, key=rank)


def calibrate():
    model = read(MODEL)
    Focus(model)
    prior = read(NET)["development"]
    signals = features_for_pair()
    table = lookup()
    rows = {}
    for _, items, *_ in groups():
        for ex in items:
            if ex.split != "dev":
                continue
            r = ex.row
            p = prior[r.key]["predictions"]["bidirectional"]
            focus = (ex.subject if r.lang == "zh" else "the " + ex.subject + " ") + ex.tail
            why = inspect_tail(focus, ex.tail, r.lang, table)
            supported = p["score"] >= MINIMUM and max(p["tags"]) < CEILING
            rows[r.key] = dict(
                lang=r.lang,
                gold=r.gold,
                hold=why,
                eligible=why in PERMITTED and supported,
                contrast=model["dev"][r.key]["score"],
                state=witness(signals[r.key]["scores"]),
            )
    require(rows.keys() == model["dev"].keys() == signals.keys(), "calibration keys")
    trials = board(rows)
    return dict(
        schema="llmguard.focus.policy.v1",
        model=sha(MODEL),
        previous=sha(BASE),
        rows=digest(rows),
        n=len(rows),
        selection=select(trials),
        board=trials,
    )


class Joint:
    def __init__(self):
        data = read(POLICY)
        require(
            data["schema"] == "llmguard.focus.policy.v1"
            and data["model"] == sha(MODEL)
            and data["previous"] == sha(BASE)
            and data["selection"] == select(data["board"]),
            "changed focus policy",
        )
        self.head = Focus(read(MODEL))
        self.ratio = data["selection"]
        self.board = data["board"][str(self.ratio)]
        require(
            all(d["cut"] >= FLOOR and d["errors"] == 0 for d in self.board.values()),
            "unsafe focus policy",
        )

    def judge(self, note, lang):
        contrast = self.head.judge(note["evidence"], lang)["score"]
        state = witness(note["prediction"]["scores"])
        value = blend(contrast, state, self.ratio)
        cut = self.board[lang]["cut"]
        return dict(
            contrast=contrast,
            state=state,
            ratio=self.ratio,
            score=value,
            cut=cut,
            reason=None if value >= cut else "unconfirmed_fault",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument("--path", type=Path, default=POLICY)
    a = p.parse_args()
    data = calibrate()
    print(data["selection"], data["board"], flush=True)
    if a.save:
        save(a.path, data)
    require(digest(data) == digest(read(a.path)), "focus policy drift")
