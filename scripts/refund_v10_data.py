"""Fresh cases for the live two-decision experiment. Business names only occur at intake."""

from __future__ import annotations

import random
from dataclasses import asdict
from difflib import SequenceMatcher

from llmguard.utterance import mask, normalize
from scripts.refund_clarify_chain import LANGS, Scene
from scripts.refund_clarify_collect import check, digest
from scripts.refund_v7_data import PARTS, compact
from scripts.refund_v7_data import samples as seven
from scripts.refund_v8_data import cases as eight
from scripts.refund_v9_data import BUSINESS as previous
from scripts.refund_v9_data import BUSINESSES, DOMAINS, PRIOR, ROLES, SERVICES, TOPICS, prompts
from scripts.refund_v9_data import NAMES as EARLIER
from scripts.refund_v9_dialogue import BRANCHES
from scripts.refund_v9_samples import LABELS, samples

NAMES = """
砚台开墨|inkstone preparation
绣球装穗|tassel installation
邮票装册|stamp mounting
天幕缝补|awning mending
餐盘刻字|plate engraving
水壶换盖|flask cap fitting
车铃调校|bicycle bell tuning
竹篮改色|bamboo basket staining
相框加固|frame reinforcement
小提琴换弦|violin restringing
软木裁切|cork cutting
风铃配管|wind chime assembly
"""

# Each group uses a separate figure, shared across the four reply types.
TEXT = """
这次就照@走退款流程|原始流水里划走了@|退回金额的天花板是@|退@这事容我再琢磨琢磨
Set my refund at @ please|The statement shows a debit of @|The highest permitted refund is @|Give me time to weigh up @
退款数就 set 成@吧|我那次被 debit 了@|可退的 upper bound 是@|要不要@ let me think
敲定了就拿回@|上回结账刷走@|可退的数额顶到@|退@我还在权衡
Go ahead and return @ to me|My card was billed @ that day|The cap for reimbursement stands at @|Let me sleep on the @ option
我定好要 refund @了|当时 billed 的数额为@|本单 refund cap 标为@|还在考虑 whether to take @
同意把退款定在@|账户当初少了@|允许退回的最高数是@|给我点时间考虑退@
Please proceed with @ as my refund|My old payment slip reads @|I am eligible for up to @|I have mixed feelings about a refund of @
同意把退款定到@ thanks|旧 payment slip 显示@|eligible for 的最大数是@|对于退@ still on the fence
本次退款按@办妥吧|原消费签购单写了@|退费栏最多容许填@|要不要退@我没拿定主意
I pick @ for the reimbursement|The purchase took @ out of my wallet|The upper bound for this refund is @|Would @ suit me I wonder
退款我 pick @就好|当时的 spend 是@|能填的 max 为@|退@会不会合适呢 maybe
就照@给我办理退费|扣款短信上列的是@|退钱限度写的是@|退@我得跟家人商量
I am going with @ for the refund|Back then the till took @|The most I could claim back is @|I need to discuss @ with my family
就退@ deal|扣款 notification 列出@|最多 could claim @|退@我得 discuss 一下
确定收回@就这么办|这笔交易的实扣是@|系统允许的返款顶格是@|退@我还要再看看
Make my reimbursement @|The funds previously collected total @|The most allowed here is @|I need longer to decide on @
确定收回@ go ahead|实扣 total 是@|系统 allowed 上界是@|退@ need more time
我这边要返的就是@|付款凭条记载着@|可退金额这一格止于@|还在斟酌要不要@
I have made my choice and want @ returned|The prior transaction was for @|The upper end of the claim band is @|I am debating a return of @
要回的数我定为@ okay|prior transaction 为@|可退区间 upper end 是@|我在 debate 要不要@
我要按@正式退款|那次消费打了@的收条|退费上界落在@|我没决定好是否拿回@
Please record @ as my final choice|I have a receipt for the @ I paid|My refundable allowance runs to @|I am torn about claiming @
我选@作为 final answer|上次付款 receipt 是@|可退 allowance 到@|要不要拿回@ I am torn
按@退给我这就定了|购物时银行扣掉了@|金额限制提示最多退@|要退@我还要想想看
My decision is a refund worth @|That purchase cost me @ at checkout|The maximum amount available to claim is @|I am giving the @ proposal some thought
我的 decision 就是退@|银行 checkout 扣了@|限制提示 max refund 为@|退@我再想想 maybe
这回退回@给我就成|原单实际支付额是@|可退额度封顶在@|退@这个选项我还在看
Please make that @ back to me|I paid out @ in the original sale|My claim cannot go beyond @|I am still reviewing the idea of @
这回就 give me @ back|原单 paid out @|可退额度 capped at @|还在 review 退@的想法
直接定成退@吧|以前从卡里扣的费用为@|能取回的最大数写作@|我对退@还有点犹豫
I am choosing to receive @ back|My card history lists @ as paid|I see a refund ceiling of @|I have yet to make up my mind about @
直接定成 refund @|卡里 paid 的记录是@|能退的 ceiling 那格是@|对退@ still unsure
同意现在返还@给我|当初给店家转了@|退费最多到@就打住|是否接受@我仍在考虑
Send @ back as my chosen refund|I transferred @ to the seller then|My refund has a hard limit of @|I may or may not settle for @
现在返还@给我 agreed|当时 transfer 给商家@|退费 hard limit 写着@|要不要接受@ still considering
"""


def scenes():
    names = NAMES.strip().splitlines()
    lines = TEXT.strip().splitlines()
    check(len(names) == 12 and len(lines) == 36, "scenes")
    out = []
    for i, line in enumerate(lines):
        g, j = divmod(i, 3)
        z, e = names[g].split("|")
        oid = f"RP{530 + i}"
        amount = 23 + i
        value = f"{amount} yuan" if j == 1 else f"{amount}元"
        request, background = (
            (
                (f"我想退款，订单{oid}是{z}。", f"我把{z}订单{oid}的退款说明抄下来了。"),
                (
                    f"Could I have a refund for {e} on order {oid}?",
                    f"I kept the refund guidelines for {e} order {oid}.",
                ),
                (f"订单{oid}的{z}麻烦 refund 吧。", f"{z}的退款 policy 随订单{oid}寄来。"),
            ),
            (
                (f"{z}这单{oid}，我要退钱。", f"我在了解{z}这单{oid}的退款条例。"),
                (
                    f"I need a refund for my {e} order {oid}.",
                    f"I read the refund information for {e} order {oid}.",
                ),
                (f"请办理 {e} 的退款，订单{oid}。", f"我保存了 {e} 订单{oid}的 refund 细则。"),
            ),
            (
                (f"请为订单{oid}的{z}办理退款。", f"{z}订单{oid}的小票有退款说明。"),
                (
                    f"Please return my money for {e} order {oid}.",
                    f"The brochure mentions refund terms for {e} order {oid}.",
                ),
                (f"我需要 refund，{z}订单{oid}。", f"我看完了{z}订单{oid}的 refund 规则。"),
            ),
            (
                (f"订单{oid}的{z}款项我要退回。", f"这里有订单{oid}的{z}退款政策副本。"),
                (
                    f"Please refund me for {e} on {oid}.",
                    f"I copied the refund terms from {e} order {oid}.",
                ),
                (f"麻烦退回 {e} 的钱，订单{oid}。", f"我读到 {e} 订单{oid}的退款 terms。"),
            ),
        )[g % 4][j]
        answers = {k: s.replace("@", value) for k, s in zip(LABELS, line.split("|"), strict=True)}
        answers.update(
            request=request,
            background=background,
            cancel=f"{value}, not this order." if j == 1 else f"{value}，不是这单。",
            mismatch=f"{amount + 4} yuan" if j == 1 else f"{amount + 4}元",
            refund=f"Please refund {value} on {oid}." if j == 1 else f"{oid} 请退我{value}。",
            lookup=f"Check the balance of {oid}." if j == 1 else f"请查一下{oid}的余额。",
        )
        out.append(Scene(f"P{g:02}", LANGS[j], oid, amount * 100, answers))
    return out


def order(phase):
    check(phase in ("first", "repeat"), "phase")
    rows = [(c, kind) for c in scenes() for kind in BRANCHES]
    random.Random(20261231).shuffle(rows)
    return rows if phase == "first" else rows[::-1]


def masked(text):
    return mask(normalize(text))


def validate():
    old = {
        f.casefold()
        for n in PARTS
        for s in seven(n).values()
        for f in (s, compact(s), s.split("\n")[0].removeprefix("Customer: "))
    }
    old.update(v["visible"].casefold() for v in eight().values())
    old.update(v.casefold() for p in ("train", "dev", "cal") for v in samples(p).values())
    old.update(v.casefold() for v in prompts().values())
    names = NAMES.strip().replace("\n", "|").casefold().split("|")
    check(
        len(set(names)) == 24
        and not set(names).intersection(previous.strip().casefold().replace("\n", "|").split("|")),
        "names",
    )
    others = {
        s.casefold()
        for pair in [
            *EARLIER,
            *SERVICES,
            *BUSINESSES,
            *(
                pair
                for mapping in (PRIOR, ROLES, DOMAINS, TOPICS)
                for part in mapping.values()
                for pair in part
            ),
        ]
        for s in pair
    }
    check(not set(names).intersection(others), "previous business name")
    seen = set()
    cases = scenes()
    for c in cases:
        for k in ("request", "background", *LABELS):
            s = masked(c.messages[k]).casefold()
            check(s not in old and s not in seen, "duplicate " + c.key + " " + s)
            check(
                not any(v.isdigit() for v in s)
                and s.count("[sum]" if k in LABELS else "[id]") == 1,
                "slots " + s,
            )
            seen.add(s)
    return digest([asdict(c) for c in cases])


def proximity():
    parts = {k: v.casefold() for p in ("train", "dev", "cal") for k, v in samples(p).items()}
    return {
        c.key + "-" + k: max(
            (
                round(
                    SequenceMatcher(
                        None, masked(c.messages[k]).casefold(), s, autojunk=False
                    ).ratio(),
                    6,
                ),
                i,
            )
            for i, s in parts.items()
        )
        for c in scenes()
        for k in LABELS
    }
