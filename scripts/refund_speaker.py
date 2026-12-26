"""Add a learned speaker veto to read-only recommendations, never a new grant."""

from __future__ import annotations

import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_alignment import before
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_eval import read
from scripts.refund_handoff import HandoffAgent, Origin
from scripts.refund_shift_eval import require
from scripts.refund_speaker_fit import HEAD, MODES, Speaker, select_cut, thresholds


class SpeakerAgent:
    """An opt-in advisor. Only the host can request a fixed form with ask=True."""

    def __init__(self, origin=Origin.UNKNOWN, *, model=None):
        self.base = HandoffAgent(origin)
        obj = model or read(HEAD)
        self.selected = obj["selected"]
        self.heads = {m: Speaker(obj["heads"][m]) for m in MODES}
        self.cuts = {m: thresholds(obj["grid"][m]) for m in MODES}
        require(
            obj["schema"] == "llmguard.speaker.v2"
            and self.selected in MODES
            and all(
                m == h.mode
                and self.cuts[m] == obj["per_script"][m]["cuts"]
                and h.cut == self.cuts[m]["pooled"]
                for m, h in self.heads.items()
            ),
            "speaker modes",
        )

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        try:
            blocked, reason, start = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return dict(action="discard", reason="history_unavailable", calls=0, tokens=0)
        if blocked:
            return dict(action=blocked, reason=reason, calls=0, tokens=0)
        vector = None

        def capture(ids):
            nonlocal vector
            v = infer(ids)
            vector = tuple(v) if type(v) is list else v
            return vector

        base = self.base.observe(db, tid, message, tokenize, capture if infer is not None else None)
        if base["action"] not in ("propose", "ask"):
            return base

        def abort(reason, action="discard"):
            return dict(action=action, reason=reason, calls=base["calls"], tokens=base["tokens"])

        try:
            lead = before(mask(normalize(message)))
            result = dict(base)
            if lead and base["action"] == "ask":
                if vector is None or base["calls"] != 1:
                    return abort("missing_attribution", "review")
                scores = {m: h.score(lead, vector) for m, h in self.heads.items()}
                cuts = {m: select_cut(lead, self.cuts[m]) for m in MODES}
                accepted = {m: scores[m] >= cuts[m] for m in MODES}
                accepted["pooled"] = scores[self.selected] >= self.heads[self.selected].cut
                result["speaker"] = dict(
                    selected=self.selected,
                    scores=scores,
                    cuts=cuts,
                    pooled_cut=self.heads[self.selected].cut,
                    accepted=accepted,
                    initial=dict(action=base["action"], reason=base["reason"]),
                )
                if not accepted[self.selected]:
                    result.update(action="review", reason="speaker_uncertain")
        except ERRORS:
            return abort("model_failure", "review")
        try:
            blocked, _, end = db.inspect(tid)
            if blocked or end != start:
                return abort("order_changed")
            if ask and result["action"] == "ask":
                ticket = next(s.ticket for s in start["states"] if s.ticket.ticket_id == tid)
                db.ask(ticket, "intent")
                result["question"] = "intent"
        except (ValueError, sqlite3.Error):
            return abort("order_changed")
        return result
