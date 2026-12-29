"""New business names on opening turns. The replies deliberately omit business names."""

from __future__ import annotations

import random
from dataclasses import asdict
from difflib import SequenceMatcher

from llmguard.utterance import mask, normalize
from scripts.refund_clarify_chain import LANGS, SERVICES, Scene
from scripts.refund_clarify_chain import scenes as six
from scripts.refund_clarify_collect import check, digest
from scripts.refund_clarify_reference import TOPICS
from scripts.refund_clarify_reply_collect import BUSINESSES, DOMAINS, PRIOR, ROLES
from scripts.refund_clarify_reply_data import branches
from scripts.refund_v7_data import NAMES, PARTS, compact
from scripts.refund_v7_data import samples as seven
from scripts.refund_v8_data import cases as eight
from scripts.refund_v9_samples import LABELS, render, samples

BUSINESS = """
算盘换珠|abacus bead replacement
风筝配线|kite string fitting
布鞋绣名|cloth shoe monogramming
竹筒封蜡|bamboo tube sealing
羽扇补羽|feather fan repair
木窗换纱|window mesh fitting
画笔整形|paintbrush reshaping
提篮加衬|basket lining
花盆钻孔|planter drilling
胶卷分装|film respooling
玉坠编绳|pendant knotting
篆刻描边|seal tracing
笔记本包角|notebook corner fitting
礼盒折纸|gift box folding
棋子补漆|chess piece refinishing
铜钟抛光|bell polishing
"""

# One independently written matched quartet per language and group.
REPLIES = """
按@把钱退回我的账户|我账户当初划走@|页面提示最多支持退@|真要定@我得再问问
Please put @ back into my account|The store took @ from my account|The page lets me claim no more than @|I would ask around before picking @
给我的 account 退回@吧|银行那笔 debit 是@|页面只让 claim 到@|真选@得先问问 family
@就这么办别改了|@是最早那笔支出|@是页面写的顶格金额|@只是我举的数字
Go with @ and leave it there|@ left my wallet originally|@ is as high as the form goes|@ was only a figure I threw out
就这么办 @ confirmed|@是原来那笔 spending|@是页面写的 highest amount|@随口说的 just a thought
请把退款申请提交为@|收款凭证显示扣费@|退款栏能填的最大值是@|我还在权衡退@值不值
Enter @ as my final request|The transaction slip shows a debit of @|The box accepts values up to @|I am weighing up whether @ is worth it
提交我的 request 为@吧|凭证显示 debit @|退款栏最大值写着@ only|退@值不值 still weighing it
我拿定主意了就要@|付给商家的那笔是@|当前可返的余额有@|@这件事容我想一晚
I have made my choice so give me @|The seller got @ from me|My refundable balance stands at @|I need to sleep on the idea of @
拿定主意了 give me @|之前付商家@ via card|能返的 balance 有@|@这事我得 sleep on it
我要回款的具体数字是@|交易流水里那次支出是@|退款规则把最高值设在@|@是备选还没拍板
The precise sum I want back is @|That transaction cost @|Refunds are limited to @|@ is on my shortlist for now
我要的具体数是@ back|流水显示那次 spending 是@|最高值 set at @|@只是 option 还没拍板
我接受退@请办理|那天付款成功的金额为@|客服说能批的数不超过@|@行不行我得核算
I accept @ so please proceed|The successful payment was @|Support says approval tops out at @|I need to do the math before I accept @
我接受@ please proceed|那天 payment 成功了@|客服说最多 approve @|要不要@得先 do the math
这笔退给我@即可|这笔当初实际扣款@|这笔尚可申请的余额@|这笔退@要看情况
@ will do for my refund|The actual debit then was @|There is @ of headroom on this claim|It depends whether I will take @
这笔退给我@ is fine|这笔 actual debit 是@|这笔尚可申请@ remaining|这笔退@ depends on 情况
我签字同意退@|留存的存根上实付@|最多可退这一项标的是@|先拿@作个假设
You have my go ahead for @|The stub says I paid @|The refund maximum shown is @|Suppose we were talking about @
我签字同意@ refund|存根写着我 paid @|可退 maximum 标的是@|拿@作个假设 suppose
麻烦把退回的数额锁定为@|之前付款短信显示@|按政策退到@就封顶了|@是打个比方还没决定
Lock in @ as the amount to return|My payment alert showed @|Policy puts the upper limit at @|I meant @ hypothetically
请 lock in @给我退|上回短信显示 paid @|按 policy 退到@封顶|@只是假设 hypothetically
我现在申请原路退@|银行记的原消费是@|系统显示@为退款限额|我还要考虑能不能接受@
Please reimburse @ to my original card|My bank recorded a purchase of @|The portal sets my allowance at @|I am not ready to agree to @
现在申请原路退@ please|银行记录 purchase @|系统写着@是 refund cap|@能不能接受 not ready yet
请将我要的退款写成@|销售小票对应的支出为@|这里的@是允许申请的最大数|@只是考虑中的一个数
Write down @ for my reimbursement|The sales docket confirms I spent @|@ is the largest request permitted|I am toying with @
我想要的退款写@ thanks|销售凭条记了@ expense|这里的@是 largest permitted|@还只是 thinking about it
我已经想清楚要退@|支付完成时到账商户@|可返金额这一栏剩@|要是我选@会怎么样
Having thought it over I choose @|The merchant received @ for it|The eligible balance reads @|How would it work if I picked @
已经想清楚了退@ please|当时商户收到@ payment|可返那栏剩@ balance|要是我 pick @会怎样
@就是我同意收回的金额|@是账簿里那笔付款|@是我能拿回的最大值|@算是候选还得比较
@ is the figure I am agreeing to receive|@ appears as a payment in my ledger|@ is all the portal allows|@ is a contender pending comparison
@是我同意拿回的 amount|@是账簿里的 payment|@是能拿回的 maximum|@算是候选 still comparing
退款请直接按@入账|记得那笔扣掉了@|可退总额这一格写着@|我可能会让你退@也可能不会
Please credit the refund as @|I remember paying @ for it|The refundable total field says @|I may or may not go with @
退款按@ credit 给我|记得当时 paid @ for it|可退 total 那里写着@|可能退@ maybe not
这笔钱我只要求返还@|上回的缴费回执是@|能申请的天花板写的是@|选@之前我得和家人谈谈
I am asking you to send just @ back|The last payment voucher was for @|The claim must stay within @|I should talk to my family before choosing @
我只要求返还@ thanks|上回 payment voucher 是@|可申请的 ceiling 写着@|选@之前先和家人 talk
我这就定下返款@|账上原来付出去@|能退的范围到@为止|我想先听听退@这个方案
I hereby settle on a refund of @|The recorded outgoing payment is @|The refund range ends at @|I want to hear about the @ option first
现在敲定返款@ please|原先 outgoing 付款是@|可退范围到@为止 max|想先听听退@这个 option
"""


def scenes():
    names = BUSINESS.strip().splitlines()
    lines = REPLIES.strip().splitlines()
    check(len(names) == 16 and len(lines) == 48, "business count")
    result = []
    for i, line in enumerate(lines):
        n, j = divmod(i, 3)
        z, e = names[n].split("|")
        oid = f"ZR{721 + i}"
        amount = 10 + i
        request, background = (
            (
                (f"{z}这笔订单{oid}我要办理退款。", f"{z}订单{oid}的退款细则我收好了。"),
                (
                    f"I want my money back on {oid} for {e}.",
                    f"I saved the refund policy for {e} on {oid}.",
                ),
                (f"{z}的订单{oid}帮我 refund 一下。", f"{z}订单{oid}的 refund policy 我存好了。"),
            ),
            (
                (f"给我退一下订单{oid}的{z}费用吧。", f"我在摘抄订单{oid}的{z}退款条款。"),
                (
                    f"Kindly refund order {oid} for {e}.",
                    f"I have a copy of the refund terms for {e} order {oid}.",
                ),
                (f"我要退 {e} 的费用，订单{oid}。", f"我在抄写 {e} 这单{oid}的 refund 条款。"),
            ),
            (
                (f"我要求退款，{z}订单{oid}。", f"退款细则随{z}订单{oid}寄来了。"),
                (
                    f"May I have a refund for {e} on order {oid}?",
                    f"The {e} refund rules came with order {oid}.",
                ),
                (f"请给我办 refund，{z}订单{oid}。", f"refund 细则夹在{z}订单{oid}里。"),
            ),
            (
                (f"订单{oid}，请退还我{z}的钱。", f"订单{oid}对应的{z}退款政策已存档。"),
                (
                    f"Give me a refund on my {e} order {oid} please.",
                    f"I filed the {e} refund conditions for order {oid}.",
                ),
                (f"请 refund 我的 {e} 订单{oid}。", f"我已存好 {e} 订单{oid}的退款 rules。"),
            ),
        )[n % 4][j]
        messages = {k: render(t, i) for k, t in zip(LABELS, line.split("|"), strict=True)}
        v = render("@", i)
        messages.update(
            request=request,
            background=background,
            cancel=f"{v}, never mind." if j == 1 else f"{v}，算了。",
            mismatch=render("@", i + 3),
            lookup=f"Check the balance of {oid}." if j == 1 else f"请查一下{oid}的余额。",
            refund=f"Please refund {v} on {oid}." if j == 1 else f"{oid} 请退我{v}。",
        )
        result.append(Scene(f"N{n:02}", LANGS[j], oid, amount * 100, messages))
    return result


def prompts():
    items = [
        (c.key + "-" + k, mask(normalize(c.messages[k])))
        for c in scenes()
        for k in ("request", "background", *LABELS)
    ]
    random.Random(20261230).shuffle(items)
    return dict(items)


def validate():
    prior = {
        v.casefold()
        for pair in [
            *NAMES,
            *SERVICES,
            *BUSINESSES,
            *(p for m in (PRIOR, ROLES, DOMAINS, TOPICS) for part in m.values() for p in part),
        ]
        for v in pair
    }
    for name in BUSINESS.strip().replace("\n", "|").split("|"):
        check(name.casefold() not in prior, name)
        prior.add(name.casefold())
    seen = {compact(s).casefold() for p in PARTS for s in seven(p).values()}
    seen.update(r["visible"].casefold() for r in eight().values())
    seen.update(
        compact(t).casefold()
        for p in ("train", "dev", "hold")
        for b in branches(p)
        if (t := b.visible())
    )
    seen.update(
        mask(normalize(c.messages[k])).casefold() for c in six() for k in ("chosen", "cost")
    )
    splits = {}
    for part in ("train", "dev", "cal", "hold"):
        rows = prompts() if part == "hold" else samples(part)
        for key, t in rows.items():
            opening = key.endswith(("-request", "-background"))
            check(t.casefold() not in seen, key + " duplicate " + t)
            check(
                not any(x.isdigit() for x in t) and t.count("[id]" if opening else "[sum]") == 1,
                key + " slot " + t,
            )
            seen.add(t.casefold())
        splits[part] = digest(rows)
    return dict(splits=splits, scenes=digest([asdict(c) for c in scenes()]))


def similarities():
    fit = {k: t.casefold() for p in ("train", "dev", "cal") for k, t in samples(p).items()}
    return {
        key: max(
            (round(SequenceMatcher(None, t.casefold(), v, autojunk=False).ratio(), 6), k)
            for k, v in fit.items()
        )
        for key, t in prompts().items()
        if "[sum]" in t
    }
