"""Opt-in joint dialogue policy. The previous policy is evaluated on the very same vector."""

from __future__ import annotations

import re
import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_alignment import HISTORY, RISK, before
from scripts.refund_cooperation import ERRORS, CooperativeAgent, CooperativeLedger
from scripts.refund_dialogue_fit import MODEL, MODES, Joint
from scripts.refund_eval import read
from scripts.refund_transfer import BOUNDARY, TOPIC, context

ARMS = ("history", "fifth", "rules", *MODES)
# A question is a real intervention. Prefer manual handling for untrusted reports,
# a second independent clause, an explicit stop, or a history query.
HOLD = re.compile(
    r"停|别|不用|不要|不退|作废|作罢|收回|取消|撤|算了|缓|放弃|暂停|保留|反悔|先放|先留|改主意|打住|"
    r"只查|哪|怎么|何时|迟迟|太久|没看到|没来|没见|没拿到|找不到|消失|欠|待退|拖|进度|"
    r"模板|例[句子]|举例|发来|转发|转告|别人|原文|引用|模仿|照抄|写法|记录|客服说|教我|"
    r"另外|顺便|再帮|还想|还要|也要|同时|以及|并且|然后|再查|还有|外加|和我|"
    r"\b(?:keep|later|retract|revoke|pause|withdraw|skip|drop|disregard|postpone|delay|wait|ignore|cancel|"
    r"nevermind|never|don't|don’t|none|instead|against|missing|late|overdue|chasing|taking|still|"
    r"where(?!\s+(?:can i|do i|to)\b)|why|when|status|report|example|sample|template|suggested|copied|forwarded|demo|"
    r"and|also|plus|besides|additionally|another|then|as well)\b",
    re.I,
)
REQUEST = re.compile(
    r"退.{0,10}(?:费|钱|款|回来)|退回|退还|退我|返还|"
    r"\b(?:refund\w*|reimburs\w*|money back|return my|pay me back)\b",
    re.I,
)


def eligible(text):
    parts = [p.strip() for p in BOUNDARY.split(text) if p.strip()]
    if len(parts) != 2 or not before(text):
        return False
    prefix, tail = parts
    # A second independent imperative after a complete refund clause is ambiguous.
    pieces = re.split(r"[,，:：]", prefix, maxsplit=1)
    if (
        len(pieces) == 2
        and REQUEST.search(pieces[0])
        and not re.fullmatch(r"(?:please|thanks|thank you|谢谢|麻烦了)", pieces[1].strip(), re.I)
    ):
        return False
    return bool(
        (REQUEST.search(prefix) or TOPIC.search(prefix))
        and re.search(r"退|返还|\b(?:refund|back|return)\b", tail, re.I)
        and not (
            HOLD.search(text) or RISK.search(text) or HISTORY.search(text) or context(text)["hold"]
        )
    )


def compare(text, base, heads, vector):
    previous = base["arms"][base["selected"]]
    choices = {k: previous for k in ARMS}
    choices["history"] = base["arms"]["history"]
    scores = {}
    lead = before(text)
    if not lead or previous["action"] == "stop":
        return choices, scores, "not_context"
    if not vector or not base["support"]:
        return choices, scores, "not_encoded"
    scores = {k: head.score(lead, vector) for k, head in heads.items()}
    offer = dict(action="ask", reason="current_context")
    decline = dict(action="review", reason="uncertain_context")
    allowed = eligible(text) and previous["action"] in ("review", "ask")
    choices["rules"] = offer if allowed else dict(action="review", reason="context_guard")
    for k, h in heads.items():
        if not allowed:
            choices[k] = choices["rules"]
        else:
            choices[k] = offer if scores[k]["margin"] >= h.cut else decline
    return choices, scores, "scored" if allowed else "context_guard"


class DialogueAgent:
    """Return evidence and a non-executable suggestion. Only ask=True can write a fixed form."""

    def __init__(self, previous=None, config=None):
        self.previous = previous or CooperativeAgent()
        obj = config or read(MODEL)
        self.selected = obj["selected"]
        self.heads = {k: Joint(obj["heads"][k]) for k in MODES}
        if self.selected not in MODES or any(k != v.mode for k, v in self.heads.items()):
            raise ValueError("wrong heads")

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")
        try:
            action, reason, start = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return dict(action="discard", reason="history_unavailable", calls=0, tokens=0)
        if action:
            return dict(action=action, reason=reason, calls=0, tokens=0)
        vector = None

        def capture(ids):
            nonlocal vector
            value = infer(ids)
            if type(value) is list:
                value = tuple(value)
            vector = value
            return value

        base = self.previous.observe(
            db, tid, message, tokenize, capture if infer is not None else None
        )
        if "arms" not in base:
            return base

        def abort(reason, action="discard"):
            return dict(action=action, reason=reason, calls=base["calls"], tokens=base["tokens"])

        try:
            text = mask(normalize(message))
            arms, joint, gate = compare(text, base, self.heads, vector)
            choice = arms[self.selected]
            result = dict(
                **choice,
                calls=base["calls"],
                tokens=base["tokens"],
                history_calls=base["history_calls"],
                path=base["path"],
                v3=base["v3"],
                score=base["score"],
                support=base["support"],
                status_score=base["status_score"],
                joint=joint,
                gate=gate,
                selected=self.selected,
                arms=arms,
            )
        except ERRORS:
            return abort("model_failure", "review")
        try:
            blocked, _, end = db.inspect(tid)
            if blocked or start != end:
                return abort("order_changed")
            if ask and choice["action"] == "ask":
                ticket = next(s.ticket for s in start["states"] if s.ticket.ticket_id == tid)
                db.ask(ticket, "intent")
                result["question"] = "intent"
        except (sqlite3.Error, ValueError):
            return abort("order_changed")
        return result
