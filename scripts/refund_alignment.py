"""Use evidence from before and after the clause boundary without granting more authority."""

from __future__ import annotations

import re

from llmguard.utterance import mask, normalize
from scripts.refund_eval import read
from scripts.refund_shift import CUT, Result
from scripts.refund_topic import MODEL, Topic
from scripts.refund_transfer import BOUNDARY, TransferAgent, context

ARMS = ("v3", "previous", "transfer", "no_topic", "guarded")
# A question about the status of an earlier transfer cannot establish a new application.
HISTORY = re.compile(
    r"进度|入账|到账|到帐|退过|已退|上次|退款记录|查[一查]*退|建议|曾经|"
    r"\b(?:(?:was|were|been|have|they|merchant) refunded|status|pending|previous|last|already|yet|still|ago|"
    r"show(?:s|ing)?|appear(?:s|ing)?|issued|processed|initiated|requested|promised|"
    r"waiting|received my refund|got (?:my |a )?refund|where(?:'s| is)|how long|when)\b",
    re.I,
)
RISK = re.compile(
    r"取消|别退|先别|暂停|等会|不用|没说|不要|不要了|代人|转述|范[本例]|台词|例句|"
    r"\b(?:stop|hold|cancel|revoke|pause|skip|later|quote|quoted|example|script|"
    r"said|says|asked me|article|draft|sample|hypothetical|withdraw)\b",
    re.I,
)
LIMITS = dict(other=0.75, withdraw=0.1, full=0.6)


def before(text):
    """Only clauses preceding a complete final request qualify for the prefix model."""
    parts = [p.strip() for p in BOUNDARY.split(text) if p.strip()]
    if len(parts) > 1 and "[id]" in parts[-1] and "[sum]" in parts[-1]:
        return " ".join(parts[:-1])
    return ""


def align(p, score, old, *, topic):
    control = old["augmented"]
    if not p["need"]:
        return control

    def answer(action, reason):
        return vars(Result(action, reason))

    if score is None:
        return answer("review", "unavailable")
    if p["eligible"] and control["action"] == "stop":
        return control
    if p["hold"] or p["risk"]:
        return answer("review", "reported_or_historical")
    # Only the transfer head was fitted to the contextual carrier distribution.
    has_prefix = p["prefix"] and p["loose"] == "prefix"
    head = "transfer" if has_prefix else "augmented"
    if p["withdraw"] >= CUT["withdraw"] or score[head][1] >= LIMITS["withdraw"]:
        return answer("review", "possible_withdrawal")
    if min(score[h][2] for h in ("local", "open")) >= LIMITS["other"]:
        return answer("review", "intent_disagreement")
    if has_prefix:
        # A second sentence can never create a proposal. Identical high-confidence
        # fallback for both arms; the extra int8 head can only recommend a new form.
        strong = old["guarded"]["action"] == "ask" and p["same_topic"]
        can_ask = (
            topic
            and p["supported"]
            and p["same_topic"]
            and score["transfer"][0] >= LIMITS["full"]
            and score["open"][0] >= LIMITS["full"]
        )
        if strong or can_ask:
            return answer("ask", "topic_check" if strong else "topic_agreement")
        return answer("review", "unresolved_prefix")
    if not p["eligible"]:
        return answer("review", "unresolved_prefix")
    return control


class AlignmentAgent(TransferAgent):
    def __init__(self, model=None):
        super().__init__()
        self.topic = Topic(model or read(MODEL))

    def plan(self, message, tokenize):
        plan, ids = super().plan(message, tokenize)
        if plan["path"] not in ("needs_review", "student", "manual"):
            return plan, ids
        text = mask(normalize(message))
        lead = before(text)
        risk = bool(HISTORY.search(text) or RISK.search(text))
        prob = self.topic.predict(lead) if lead else None
        eligible = plan["need"]
        supported = bool(prob and prob[0] >= self.topic.minimum)
        if not eligible and supported and not risk and plan["loose"] == "prefix":
            meta = context(text)
            if meta["same_topic"] and not meta["hold"] and plan["withdraw"] < CUT["withdraw"]:
                plan.update(meta, need=True)
        plan.update(
            prefix=bool(lead), topic=prob, supported=supported, risk=risk, eligible=eligible
        )
        return plan, ids

    def results(self, plan, score):
        base = plan
        if plan["need"] and not plan["eligible"]:
            base = dict(plan, need=False)
        old = super().results(base, score)
        return dict(
            v3=old["v3"],
            previous=old["previous"],
            transfer=old["guarded"],
            no_topic=align(plan, score, old, topic=False) if base["need"] else old["augmented"],
            guarded=align(plan, score, old, topic=True),
        )
