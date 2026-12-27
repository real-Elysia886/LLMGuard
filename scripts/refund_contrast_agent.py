"""Combine one contextual Q8 read with lexical evidence transferred before deployment."""

from __future__ import annotations

from types import MappingProxyType

from scripts.refund_contrast import Contrast, choose
from scripts.refund_contrast_features import signals
from scripts.refund_contrast_gate import settings, support
from scripts.refund_contrast_lexicon import lookup
from scripts.refund_contrast_scope import evidence
from scripts.refund_handoff import Origin


class Scoped(Contrast):
    """The gate cannot promote a proposal. The inherited host owns the only write path."""

    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None):
        super().__init__(origin, catalog=catalog)
        obj = settings()
        self.table = MappingProxyType(lookup())
        self.selected = obj["selected"]
        self.board = obj["board"]

    def resolve(self, d, lead, item, vector):
        old = {k: d[k] for k in ("action", "reason")}
        scope = evidence(lead, item, self.table)
        channel = scope["channel"]
        agree = support(d["grounding"]["heads"], channel)
        scores = {}
        if not scope["hold"]:
            x = signals(lead, item)
            for k, h in self.heads.items():
                z = h.score(x, vector, "free")
                floor = self.board["full"][k]["cut"][channel]
                scores[k] = dict(z, cut=floor, passed=z["score"] >= floor)
        d["contrast"] = dict(
            initial=old, **scope, support=agree, scores=scores, selected=self.selected
        )
        if scope["hold"]:
            d.update(action="review", reason=scope["hold"])
        else:
            d.update(choose(old, agree, scores[self.selected]))
