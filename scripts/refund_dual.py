"""One read for two views of a complaint. The host alone can ask a fixed intent question."""

from __future__ import annotations

import math
import re

from llmguard.utterance import mask, normalize
from scripts.refund_components_book import locate
from scripts.refund_focus import BANNED, CLAUSES, FocusAgent, event_guard, folded, scope_for
from scripts.refund_focus_policy import PERMITTED, blend
from scripts.refund_sequence import entitled
from scripts.refund_sequence_agreement import PEAK, witness
from scripts.refund_shift_eval import require
from scripts.refund_token_replay import stub
from scripts.refund_token_scope import inspect_tail

EN_OPEN = re.compile(
    r"(?:(?:please|kindly) )?(?:i(?:'d| would)? (?:really |just )?(?:want|need|request|ask for|would like|like|appreciate|am asking for)|i'm (?:looking|hoping) to|(?:could|would|can) you(?: please| kindly)?|(?:may|can|could) i|please|kindly)\b"
)
EN_WORDS = frozenset(
    "i i'd i'm would really just appreciate looking hoping am asking ask for want need like request please kindly can could may you my me myself have get give back refund refunded reimbursement return returned reimburse pay paid spent cost charge money fee amount payment purchase that went towards originally on order the a of this in to thanks".split()
)
EN_REFUND = re.compile(
    r"\b(?:refund|refunded|return|returned|reimburse|reimbursement)\b|\b(?:give|get|pay|have) (?:me |my |the )?(?:\[sum\] )?back\b"
)
ZH_PART = re.compile(
    r"\[id\]|\[sum\]|可不可以|能不能|可以|能否|麻烦|劳驾|拜托|烦请|请问|帮我|给我|替我|"
    r"本人|我想|我要|希望|申请|要求|想要|原路|原先|付过|付了|支付|花了|花费|订单|编号|"
    r"这个|这笔|这单|这次|那笔|那单|款项|费用|金额|全额|退还|退回|退款|退费|退钱|返还|还给我|"
    r"拿回|要回|回来|谢谢|一下|这边|[我能把将为在花付的元块钱费款笔单退请还吗么呀吧呗来想]"
)
ZH_INTENT = re.compile("我|请|麻烦|劳驾|拜托|烦请|申请|要求|希望|能否|可以|能不能|本人")
ZH_REFUND = re.compile("退|返还|拿回|要回|还给我")
LIMIT = PEAK


def money_only(req, lang):
    if req.count("[id]") != 1 or req.count("[sum]") != 1:
        return False
    if lang == "en":
        words = req.split()
        return bool(
            EN_OPEN.match(req)
            and EN_REFUND.search(req)
            and 4 <= len(words) <= 24
            and all(x in EN_WORDS or x in ("[id]", "[sum]") for x in words)
            and not re.search(
                r"\b(?:to (?!get\b|me\b|myself\b|have\b)|give (?!me\b)|pay (?!me\b)|for you\b|your\b|my order for)\b",
                req,
            )
            and not re.search(r"\b(?:refund|return|reimburse) you\b", req)
        )
    compact = req.replace(" ", "")
    return bool(
        lang == "zh"
        and ZH_INTENT.search(compact)
        and ZH_REFUND.search(compact)
        and not ZH_PART.sub("", compact)
    )


def expanded(message, snap, table):
    """Recognize only a complete, bound two-clause request omitted by the old host."""
    if scope_for(message, snap, table)["hold"] != "incomplete_request":
        return None
    text = folded(mask(normalize(message)))
    m = CLAUSES.fullmatch(text)
    if not m:
        return None
    fault, request = (1, 3) if "[id]" in m[3] else (3, 1)
    body = m[fault].strip()
    lang = "zh" if re.search("[一-鿿]", body) else "en"
    request_text = m[request].strip()
    if (
        m[fault + 1] in ("?", "？")
        or BANNED.search(body)
        or not re.fullmatch(
            r"[一-鿿]{4,45}" if lang == "zh" else r"[a-z]+(?:[ '-][a-z]+){1,25}", body
        )
        or not money_only(request_text, lang)
    ):
        return None
    match = locate(snap, body, lang)
    if match["hold"]:
        return None
    tail = body[match["predicate"] :]
    why = inspect_tail(body, tail, lang, table)
    if why not in PERMITTED or event_guard(tail, lang):
        return None
    offset = m.start(fault) + len(m[fault]) - len(m[fault].lstrip())
    a = offset + match["predicate"]
    b = offset + len(body)
    require(text[a:b] == tail and 0 <= a < b <= len(text), "detached predicate")
    return dict(
        hold=None,
        lang=lang,
        start=a,
        end=b,
        subject=offset + match["start"],
        subject_end=offset + match["end"],
        request_first=request == 1,
        prior=why,
        stamp=snap.stamp,
        epoch=snap.epoch,
    )


def corroborate(agent, d, text):
    """Use both directions and the original state floor. Contrast is diagnostic only."""
    item = d["position"]
    lang = item["scope"]["lang"]
    if "contextual" in d:
        pred = d["contextual"]["standalone"]
        agree = d["contextual"]["agreement"]
    else:
        note = d["focus"]
        pred = note["prediction"]
        agree = note["agreement"]
        diagnostic = note["joint"]
        contrast = diagnostic["contrast"]
        state = witness(item["prediction"]["scores"])
        ratio = agent.joint.ratio
        cut = agent.joint.board[lang]["cut"]
        require(
            type(contrast) is float
            and math.isfinite(contrast)
            and contrast == agent.joint.head.judge(item["evidence"], lang)["score"],
            "invalid contrast",
        )
        z = blend(contrast, state, ratio)
        require(
            diagnostic
            == dict(
                contrast=contrast,
                state=state,
                ratio=ratio,
                score=z,
                cut=cut,
                reason=None if z >= cut else "unconfirmed_fault",
            ),
            "unexpected diagnostic",
        )
    entitled(agent.model, lang, item["evidence"], d["sequence"], pred)
    require(agree == agent.rule.judge(text, item, pred), "invalid agreement")
    head = pred["readouts"]["forward"]
    peak = max(head["tags"])
    return dict(
        peak=peak,
        position=head["peak_span"],
        limit=LIMIT,
        veto=agree["reason"] or ("forward_intrusion" if peak >= LIMIT else None),
    )


class DualAgent(FocusAgent):
    """The published research entry point. Input, catalogue and ticket are independently bound."""

    def refine(self, ctx, d):
        super().refine(ctx, d)
        prior = stub(d)
        new_scope = False
        if (
            d["reason"] == "context_guard"
            and d["action"] == "review"
            and not ctx.calls
            and d.get("focus", {}).get("veto") == "incomplete_request"
            and ctx.infer is not None
            and ctx.eligible()
        ):
            scope = expanded(ctx.message, ctx.snapshot, self.base.table)
            if scope and (data := ctx.extend(d)) is not None:
                d["focus"]["scope"] = scope
                self.decide(d, scope, ctx.text, data)
                new_scope = True
        revisit = (
            d["reason"] in ("supported_defect", "focus_request") and d["action"] == "ask"
        ) or (
            d["reason"] == "context_guard" and d.get("focus", {}).get("veto") == "unconfirmed_fault"
        )
        if revisit:
            require(
                ctx.calls == 1 and ctx.eligible() and ctx.snapshot.status == "ready",
                "unbound read",
            )
            evidence = corroborate(self, d, ctx.text)
            d["dual"] = dict(prior=prior, expanded=new_scope, **evidence)
            if evidence["veto"]:
                d.update(action="review", reason=evidence["veto"])
            elif d["reason"] != "supported_defect":
                d.update(action="ask", reason="dual_request")
        elif new_scope:
            d["dual"] = dict(prior=prior, expanded=True, veto=d["focus"]["veto"])
