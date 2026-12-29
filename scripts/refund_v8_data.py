"""A fresh controlled reply set. Within each triplet even the amount is identical."""

from __future__ import annotations

import random
from difflib import SequenceMatcher
from typing import Any

from llmguard.amount_reply import candidate
from llmguard.form_session import _RETRACT
from llmguard.utterance import mask, normalize
from scripts.refund_clarify_collect import check
from scripts.refund_v7_data import LANGS, PARTS, compact, samples

LABELS = ("selected", "record", "undecided")
# Each consecutive block of three lines is one cluster (Chinese, English, mixed).
TRIPLES = """
把退款定在@吧|退款手续收费@|退@的话我得想想
Settle my claim for @ please.|The refund processing charge is @.|I'm weighing a refund of @.
我的 refund 定为@|refund processing 费是@|退@我还在考虑中 maybe
我要回的就是@|账上显示可退上限为@|@算个备选
Put me down for @.|My refund limit is @.|I might go with @.
@ 就是我的 final decision|我的 refund limit 为@|@ is an option 还在看
我敲定的数目为@|申请表的示例金额是@|@只是暂时的想法
My final figure is @.|The sample refund form shows @.|@ is a rough idea so far.
final 金额我敲定@|示例里的 refund 是@|@ 暂作 draft
按我选的@退就行|上次的退款记录写着@|@还得等我点头
Please go with my pick of @.|My last refund came to @.|@ is pending my decision.
按我 pick 的@退吧|上次 refund 记的是@|@ pending 我决定
确定啦，我要@|我买了@的退款保障|能退@的话再商量
Yes, I choose @ for this.|Refund protection cost me @.|I'd consider @ if available.
确定要@ for this|refund 保障花了@|@ if possible 我再想想
我的退款要求就写@|发票备注里的退款服务费是@|@只是我在试算
Enter @ as my requested amount.|The invoice lists @ for refund handling.|I'm running the numbers at @.
申请金额填@ please|invoice 上的退款服务费是@|@ 是我 trial 算的
麻烦照@退回到我这|当时含税总额@|@我还没拿定主意
I'd like @ returned to me.|I paid @ including tax.|I'm torn about @.
麻烦 return @给我|含 tax 总价@|我对@还有 doubts
@，这就是我的最终选择|退款页面显示运费@|@，这只是个假设
@ is my final selection.|Shipping on the refund page is @.|@ is hypothetical.
@ 就是 final 选择|refund 页面运费@|@ 是 hypothetical 情况
请把我申请的款项定为@|退货运费险价格@|@得看运费再说
Make my claim for @.|Return insurance was @.|@ depends on shipping costs.
这笔 claim 就定@|return 保险价格@|@ depends on 运费
我确定申请退回@|订单上注明可退额度@|@等我确认后再定
I've settled the amount at @.|The order lists @ as refundable.|@ awaits my confirmation.
我确认 refund @|单据上写 refundable @|@ awaits 我的确认
金额栏按@提交吧|账单中的预付款为@|@还在讨论中
Use @ in the amount box.|The deposit on my bill was @.|@ is still up for debate.
金额栏 use @吧|bill 上预付款@|@ 仍在 discussion
退给我的数目就要@|发票收款合计@|先假定是@看看
Return @ to me, that's my choice.|The invoice total paid is @.|Suppose the amount were @.
退给我的数目就要@ thanks|invoice 上支付合计@|假设金额是@ for now
请按@给我退款，已决定|退货扣款标准是@|@只是候选金额
I confirm @ as the amount to return.|The standard return deduction is @.|@ is on my shortlist.
请按@ refund 我决定了|return 扣款标准@|@ 只是 candidate 金额
我决定只收回@|单据注明退款差价为@|@暂时还定不下来
I've chosen to claim just @.|The refund adjustment listed is @.|@ is still tentative.
我决定只拿@ back|单据的 refund adjustment 是@|@ 暂时 tentative
就按@处理我的申请|确认邮件中列着手续费@|@还要和家里商量
Process my request for @.|The confirmation email lists a fee of @.|I need to discuss @ at home.
按@ process 我的申请|confirmation 邮件写手续费@|@ 还得跟 family 商量
退款数目我已经选定@|支付凭证上实付@|@能接受与否还没想好
My chosen refund figure is @.|The payment slip shows @ paid.|I'm unsure whether to accept @.
我的 refund 数目已选定@|payment slip 上实付@|我对@ still unsure
"""


def cases():
    seen = {
        compact(v).casefold()
        for part in PARTS
        for k, v in samples(part).items()
        if k.endswith(("-chosen", "-cost"))
    }
    check(len(seen) == 396, "previous turn inventory")
    lines = TRIPLES.strip().splitlines()
    check(len(lines) == 48, "triplets")
    rows: dict[str, dict[str, Any]] = {}
    for i, line in enumerate(lines):
        language = LANGS[i % 3]
        group = f"T{i // 3:02}"
        yuan = 21 + i
        unit = " yuan" if language == "en" else "元"
        for tag, template in zip(LABELS, line.split("|"), strict=True):
            key = f"{group}-{language}-{tag}"
            text = template.replace("@", str(yuan) + unit)
            visible = mask(normalize(text))
            check(
                visible.casefold() not in seen
                and visible.count("[sum]") == 1
                and not any(ch.isdigit() for ch in visible),
                key + " duplicate or amount",
            )
            full = candidate("Refund [id].", text, yuan * 100)
            check(full is None or compact(full) == visible, key)
            reachable = full is not None and not _RETRACT.search(text)
            rows[key] = dict(
                group=group,
                lang=language,
                order=f"QD{220 + i}",
                cents=yuan * 100,
                tag=tag,
                text=text,
                visible=visible,
                reachable=reachable,
            )
    check(len({r["visible"].casefold() for r in rows.values()}) == 144, "repeated input")
    items = list(rows.items())
    random.Random(20261229).shuffle(items)
    return dict(items)


def neighbors(rows):
    previous = {
        k: compact(t).casefold()
        for part in PARTS
        for k, t in samples(part).items()
        if k.endswith(("-chosen", "-cost"))
    }
    return {
        k: max(
            (round(SequenceMatcher(None, r["visible"].casefold(), v, autojunk=False).ratio(), 6), j)
            for j, v in previous.items()
        )
        for k, r in rows.items()
    }
