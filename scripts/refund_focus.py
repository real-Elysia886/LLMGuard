"""Opt-in, one-read clarification route. An untrusted score cannot name an action or an order."""

from __future__ import annotations

import re
import sqlite3

from llmguard.utterance import mask, normalize
from scripts.refund_bridge_agent import INTERFERENCE
from scripts.refund_components_book import locate
from scripts.refund_cooperation import ERRORS, CooperativeLedger
from scripts.refund_focus_policy import PERMITTED, Joint
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_sequence import SequenceAgent, entitled
from scripts.refund_shift_eval import require
from scripts.refund_span import bound, valid
from scripts.refund_span_rules import (
    BANNED,
    CONFLICT,
    OTHER,
    QUOTED,
    RELAY,
    STATUS,
    defer,
    financial,
    folded,
    invalid,
    protection,
)
from scripts.refund_token_agent import check_scope, validate
from scripts.refund_token_replay import stub
from scripts.refund_token_scope import inspect_tail

# Every character in the two clauses must be accounted for. In particular no suffix
# truncation is allowed, even when the beginning of a request has valid slots.
CLAUSES = re.compile(
    r"([^，。,;；.!！？?、]+)([，。,;；.!！？?、]) *([^，。,;；.!！？?、]+)([。.！!？?]?)"
)
ADDITIONAL = re.compile(
    r"(?:(?:请|麻烦|希望|我想|我要|想|求|请帮我|我想让你们)?(?:把)?(?:我在)?"
    r"(?:退还|退回|退|退我|退给我|给我退|拿回|退回给我)?(?:订单)? *\[id\] *"
    r"(?:这单|这笔|付|支付)?的?(?:退|退我)? *\[sum\] *(?:退回来|退给我|退回|退还|呗|行吗|吧|好吗|谢谢)?)|"
    r"(?:please |could you |can you )?(?:give me back|return|refund|reimburse|pay me back)"
    r" (?:my |the )?\[sum\] (?:i (?:paid|spent) )?(?:on|for) (?:order )?\[id\](?: please)?|"
    r"(?:i am claiming|i'd like|i want|i need|could i get|can i get|any chance of getting)"
    r" (?:my |the )?\[sum\] back (?:on|for) (?:order )?\[id\]|"
    r"i paid \[sum\] for (?:order )?\[id\] and i want my money back"
)
# A bare instruction or an arrangement with no event is not a current defect.
EVENT = re.compile(
    r"了|不|没|就|才|都|总|一直|太|变得|出现|无法|已经|每次|反复|[断破坏裂漏损掉烂卡]|"
    r"\b(?:[a-z]+ed|[a-z]+n't|[a-z]+s|cannot|not|no|never|was|were|are|is|has|had|"
    r"fell|broke|tore|came|went|lost|bent|shrank|stuck|missing|broken|apart|off|badly|"
    r"whenever|within|every|after|before|during)\b"
)
COMMAND = re.compile(
    r"一下吧|[调铺钉拧缠装套收放拉折叠加剪切换贴挪]一点|"
    r"[加铺送带倒放撒改]点|(?:再|也|顺便|顺带|另外)(?:给|来|做|放|装|调|加|换|开|关)|"
    r"\b(?:also|then|instead|please|plus|and|or|another|extra|more|change|remove|insert|attach|"
    r"adjust|lower|raise|move|rotate|mix|tighten|loosen|turn|switch|set|replace|play|start|send|"
    r"schedule|book|add|delete|cancel|rename|update|pay|print|call|install|trim|resize)\b|"
    r"\b[a-z]+ed (?!it |the |as |right |straight |all |my )[a-z]+ (?:away|up|down|out|off|on)\b"
)


def event_guard(tail, lang):
    if INTERFERENCE.search(tail) or COMMAND.search(tail):
        return "possible_operation"
    if not EVENT.search(tail) or (
        lang == "en" and re.fullmatch(r"[a-z]+ (?:in|into) [a-z]+", tail)
    ):
        return "unasserted_event"
    return None


def scope_for(message, snap, table):
    if bad := invalid(message):
        return dict(hold=bad)
    s = folded(mask(normalize(message)))
    if (
        len(s) > 360
        or s.count("[id]") != 1
        or s.count("[sum]") != 1
        or not re.fullmatch(r"[a-z一-鿿\[\] ，。,;；.!！？?、'-]+", s)
    ):
        return dict(hold="ambiguous_slots")
    veto = protection(message) or defer(message)
    if veto or any(pattern.search(s) for pattern in (CONFLICT, RELAY, QUOTED, STATUS, OTHER)):
        return dict(hold=veto or "conflicting_request")
    m = CLAUSES.fullmatch(s)
    if not m:
        return dict(hold="clause_count")
    fault, request = (1, 3) if "[id]" in m[3] else (3, 1)
    body = m[fault].strip()
    req = m[request].strip()
    if (
        "[id]" not in req
        or "[sum]" not in req
        or not (
            financial(req)
            or (
                ADDITIONAL.fullmatch(req)
                and re.search(r"退|拿回|refund|return|reimburse|back", req)
            )
        )
    ):
        return dict(hold="incomplete_request")
    lang = "zh" if re.search("[一-鿿]", body) else "en"
    if (
        m[fault + 1] in ("?", "？")
        or BANNED.search(body)
        or not re.fullmatch(
            r"[一-鿿]{4,45}" if lang == "zh" else r"[a-z]+(?:[ '-][a-z]+){1,25}", body
        )
        or (lang == "zh") != bool(re.search("[一-鿿]", req))
    ):
        return dict(hold="unbound_complaint")
    match = locate(snap, body, lang)
    if match["hold"]:
        return dict(hold=match["hold"])
    tail = body[match["predicate"] :]
    prior = inspect_tail(body, tail, lang, table)
    if prior not in PERMITTED:
        return dict(hold=prior)
    if why := event_guard(tail, lang):
        return dict(hold=why)
    offset = m.start(fault) + len(m[fault]) - len(m[fault].lstrip())
    a, b = offset + match["predicate"], offset + len(body)
    require(s[a:b] == tail and 0 <= a < b <= len(s), "bad focus offsets")
    return dict(
        hold=None,
        lang=lang,
        start=a,
        end=b,
        subject=offset + match["start"],
        subject_end=offset + match["end"],
        request_first=request == 1,
        prior=prior,
        stamp=snap.stamp,
        epoch=snap.epoch,
    )


class FocusAgent(SequenceAgent):
    def __init__(self, origin=Origin.UNKNOWN, *, catalog=None, book=None, offline=False):
        super().__init__(origin, catalog=catalog, book=book, offline=offline)
        self.joint = Joint()

    def decide(self, d, scope, text, data):
        trace = dict(
            ids=data.ids,
            offsets=data.offsets,
            binding=digest([text, data.ids, data.offsets, data.last]),
        )
        note = check_scope(self.base.model, self.base.table, scope, text, data)
        d.update(sequence=trace, position=note)
        if "prediction" not in note:
            d["focus"]["veto"] = note["reason"]
            return
        pred = self.model.evaluate(text, trace, note, self.base.table)
        entitled(self.model, scope["lang"], note["evidence"], trace, pred)
        agreement = self.rule.judge(text, note, pred)
        joint = self.joint.judge(note, scope["lang"])
        why = agreement["reason"] or joint["reason"]
        d["focus"].update(prediction=pred, agreement=agreement, joint=joint, veto=why)
        if not why:
            d.update(action="ask", reason="focus_request")

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        if type(ask) is not bool or not isinstance(db, CooperativeLedger):
            raise ValueError("invalid host")
        calls = tokens = 0

        def stop(reason, action="discard"):
            return dict(action=action, reason=reason, calls=calls, tokens=tokens)

        try:
            blocked, why, start = db.inspect(tid)
            if blocked:
                return stop(why, blocked)
            if self.origin is not Origin.CUSTOMER:
                return stop("unverified_channel", "review")
            state = next(s for s in start["states"] if s.ticket.ticket_id == tid)
            ticket = state.ticket
            oid = ticket.order_id
            title = self.catalog.find(oid) if self.catalog else None
            snap = self.book.get(oid, title)
        except (ValueError, sqlite3.Error, StopIteration):
            return stop("history_unavailable")

        def once(ids):
            nonlocal calls, tokens
            block, _, now = db.inspect(tid)
            require(
                not calls
                and not block
                and start == now
                and self.book.get(oid, title) == snap
                and valid(ids),
                "stale or duplicate read",
            )
            calls, tokens = 1, len(ids)
            return infer(ids)

        try:
            # Defer even a pre-existing form until both checks and the final lock.
            d = super().observe(db, tid, message, tokenize, once if infer is not None else None)
            require((calls, tokens) == (d["calls"], d["tokens"]), "usage mismatch")
            if d["reason"] == "supported_defect" and d["action"] == "ask":
                scope = d["position"]["scope"]
                tail = folded(mask(normalize(message)))[scope["start"] : scope["end"]]
                why = event_guard(tail, scope["lang"])
                d["focus"] = dict(prior=stub(d), veto=why)
                if why:
                    d.update(action="review", reason=why)
            elif d["reason"] == "context_guard" and d["action"] == "review" and not calls:
                scope = scope_for(message, snap, self.base.table)
                if not scope["hold"] and not bound(state, message):
                    scope = dict(hold="unbound_request")
                d["focus"] = dict(prior=stub(d), scope=scope, veto=scope["hold"])
                if not scope["hold"]:
                    text = mask(normalize(message))
                    if infer is None:
                        d["focus"]["veto"] = "unavailable"
                    elif (ids := tokenize(text)) == []:
                        d["focus"]["veto"] = "token_limit"
                    else:
                        require(valid(ids), "invalid tokens")
                        seq = tuple(ids)
                        data = once(list(seq))
                        validate(data, text, seq, self.offline)
                        d.update(calls=calls, tokens=tokens)
                        self.decide(d, scope, text, data)
        except ERRORS:
            d = stop("model_failure", "review")
        except sqlite3.Error:
            return stop("history_unavailable")

        try:
            with self.book.stable(oid, title, snap) as same:
                blocked, _, end = db.inspect(tid)
                if blocked or end != start:
                    return stop("order_changed")
                if not same:
                    return stop("catalog_changed")
                if ask and d["action"] == "ask":
                    db.ask(ticket, "intent")
                    d["question"] = "intent"
                return d
        except (ValueError, sqlite3.Error):
            return stop("order_changed")
