"""Single-message routing on an independently received, review-only ticket.

The host chooses an ingress adapter. Text and embedding values have no way to set
this attribute. The early guard is a veto only. A positive match never triggers
a form or proposal without the full joint policy.
"""

from __future__ import annotations

import re
import sqlite3
from enum import Enum

from llmguard.utterance import candidate, mask, normalize
from scripts.refund_alignment import before
from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_dialogue import DialogueAgent, eligible


class Origin(Enum):
    UNKNOWN = "unknown"
    CUSTOMER = "customer"
    FORWARDED = "forwarded"
    STAFF = "staff"


# Ownership is not an authorization. An imperative or a first-person predicate is
# evidence that a separate lead clause requests a refund here. Quoted first-person
# words may satisfy this test, so reported speech has priority over it.
SELF = re.compile(
    r"(?:我(?:本人|自己|们)?(?:现在|真的|就|只|得|要|想|需要|申请|决定|希望|打算|要求|请|来|请求)|"
    r"请|麻烦|帮我|给我|我要|想(?:要|申请)?|能否|能不能|求|please).{0,24}(?:退|返还|refund|money back)|"
    r"退(?:给)?我|"
    r"(?<![a-z])(?:i(?:['’]d|\s+would)?\s+(?:like|want|need|request|ask|demand|wish|seek)|"
    r"i(?:['’]m|\s+am)\s+(?:requesting|asking|looking|seeking)|"
    r"(?:could|can|will|would)\s+(?:i|you)|please|give me|i['’]ll take|we (?:want|need|request))"
    r"(?=\s).{0,56}(?:refund|reimburs|money back|fee back|payment back|退|返还)|"
    r"^(?:refund (?:my|me)|return my|pay me back)\b",
    re.I,
)
RELAY = re.compile(
    r"代(?:为|办|他|她|客|同|朋|人)|替(?:他|她|我|人|别|朋|同|家|客|买|卖)|"
    r"(?:帮|给)(?:其|他|她|亲|别|朋|同|客|买|卖)|"
    r"转述|捎话|带话|传话|口信|转来|照着|照念|念一|原句|写着|写的|写道|"
    r"说[的是过要想]|听到|提到|提起|表示|自称|拜托|委托|托我|叫我|嘱咐|留言|截[图屏]|"
    r"对话|剧本|示范|范文|摘自|抄自|同事|朋友|顾客|客户|游客|买家|乘客|队友|同学|邻居|"
    r"[他她](?:的|要|想|也|希望|要求|需要|申请|让我|请)|"
    r"\b(?:on behalf|for someone|for (?:her|him|them)|someone else|their|hers?|his|"
    r"(?:pass|send|carry)(?:ing)? (?:along|on)|relay\w*|represent\w*|convey\w*|"
    r"recit\w*|repeat\w*|quot\w*|report\w*|messag\w*|wording|line reads|screenshot|transcript|"
    r"reads?|read out|tells?|told|heard|wrote|saying|goes like|according to|"
    r"they|she|he|someone|friend|customer|client|colleague|visitor|passenger|travell?er|"
    r"guest|buyer|relative|neighbou?r|sister|brother|partner|roommate|classmate|coworker)\b|"
    r"\b\w+['’]s\s+(?:own\s+)?(?:request|refund|words|application)\b",
    re.I,
)


def precheck(text, *, ownership=True):
    lead = before(text)
    if lead and not eligible(text):
        return "context_guard"
    if ownership:
        if RELAY.search(text):
            return "possible_relay"
        if lead and not SELF.search(lead):
            return "unclear_speaker"
    return None


class HandoffAgent:
    """Use one instance per ingress type. No tool dispatch or second-turn inference here."""

    def __init__(self, origin=Origin.UNKNOWN, *, policy=None):
        if type(origin) is not Origin:
            raise ValueError("host origin required")
        self._origin = origin
        self.policy = policy or DialogueAgent()

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("cooperative host required")

        def end(reason, action="review"):
            return dict(action=action, reason=reason, calls=0, tokens=0)

        try:
            blocked, reason, initial = db.inspect(tid)
        except (ValueError, sqlite3.Error):
            return end("history_unavailable", "discard")
        if blocked:
            return end(reason, blocked)
        if self._origin is not Origin.CUSTOMER:
            return end("unverified_channel")
        if type(message) is not str or not message.strip() or len(message) > 1024:
            return end("input_limit")
        try:
            draft = candidate(message)
            veto = precheck(mask(normalize(message)))
        except (TypeError, ValueError):
            return end("invalid_input")
        if veto:
            # No tokenization, network, drafting or storage is needed for a veto.
            p = draft.proposal
            if not p or p.tool != "refund":
                return end(draft.reason, "stop")
            state = next(s for s in initial["states"] if s.ticket.ticket_id == tid)
            if p.order_id != state.ticket.order_id:
                return end("scope", "discard")
            if p.amount_cents != state.ticket.authorized_cents:
                return end("amount", "discard")
            if p.amount_cents > state.order.available:
                return end("balance", "discard")
            return end(veto)
        # The embedded policy re-inspects the order, validates the slots, checks
        # for concurrent changes and can ask only inside the host transaction.
        return self.policy.observe(db, tid, message, tokenize, infer, ask=ask)
