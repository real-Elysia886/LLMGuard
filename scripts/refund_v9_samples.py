"""Training, development and calibration examples only. No evaluation imports."""

from llmguard.utterance import mask, normalize
from scripts.refund_clarify_chain import LANGS
from scripts.refund_clarify_collect import check

SEEDS = (411, 587, 941)
LABELS = ("chosen", "history", "ceiling", "unsure")
TRAIN = """
我确认退@|我以前付了@|最高能退@|退@还要考虑
I confirm a refund of @|I had paid @|I can get at most @|I am considering @
我确认此次 refund @|当时我 paid @|上限是 @ max|退@ still thinking
给我按@退钱|当时扣了@|最多只给退@|@我还没想好
I want @ refunded now|The original debit was @|No more than @ is possible|Not sure about @ yet
我想要 @ refunded|扣过@ before|最多 only @|@ 还没 decide
我的退款定为@|收银记录是@|可退额度为@|我可能会选@
My refund will be @|The charge came to @|The refund limit is @|I might go for @
我的 refund 定在@|当时 cost 是@|refund limit 为@|我 maybe 会选@
退给我@就行了|之前的价格是@|退款不能超过@|@只是个想法
Send @ back now|The old price was @|They cannot refund over @|@ is just an idea
给我退@ now|之前的 price 有@|不能超过 @ cap|@ 只是 idea
就退这个金额@|原先的费用有@|能拿回的上限是@|我在犹豫要不要@
I am opting for @|The fee back then was @|@ is the most allowed|I am debating whether to take @
我选这个 amount @|原先的 fee 有@|最多能拿@ back|要不要@ unsure
我决定让你退@|上回结账花了@|@是我能申请的最高额|@我没做决定
I decided to request @|I spent @ at checkout|@ is the maximum I may claim|I have not decided on @
我决定拿@ back|上次 spent @|@ 是 maximum 可退额|@ 还没做 decision
@就是我申请的退款|@是之前的账单|@是可退款上限|@还没定下来
@ is my requested refund|@ was on the bill|@ is the refund ceiling|@ is not settled yet
@ 就是我的 request|@ 是上次 bill|@ 是可退 ceiling|@ 还没 settled
退款请填@|付出去的数额为@|可退余额只剩@|假如能退@就好了
Put @ on my refund form|The amount paid was @|Only @ is available to refund|What if I chose @
退款填@ please|付款 amount 是@|剩下@ available|要是选@ what if
这次我要退@整|这笔钱之前收了@|@是允许的限额|@还得商量一下
I choose exactly @|I was charged @ before|The permitted cap is @|I need to discuss @ first
这次要退 exactly @|上次 charge 是@|允许的 cap 是@|@ 得 discuss 一下
请照@操作退款|原单金额是@|最多可返还@|@是暂时的打算
Process a refund for @|The original total was @|They allow up to @|@ is a tentative figure
请 process 退款@|原单 total 是@|up to @ 可以退|@ 只是 tentative
同意本次退@|最初付款用了@|可申请的额度是@|先想想是否选@
I agree to take @|My initial payment was @|The eligible amount is @|Let me think about @
同意这次 refund @|最初 payment 为@|可申请额度 @ eligible|让我 think 一下@
请返给我@吧|那时买单交了@|退款范围止于@|还不确定是不是@
I will take @ as my refund|The purchase came to @|The range stops at @|I am uncertain about @
请给我返@ back|那时 purchase 花了@|范围到@ max|不确定是不是@ yet
"""

DEV = """
请帮我落实@退款|之前从卡里走了@|@是最大可退金额|@还在考虑中
Arrange @ back for me|My card showed @|@ is the highest refund|Still considering @
落实 refund @|卡里出了@ before|最高 refund 是@|@ 还在考虑中 maybe
就给我办理@|以前缴纳了@|@是能报退的上限|退不退@尚未确定
File my claim for @|I handed over @|My claim is capped at @|I am undecided about claiming @
就给我办@ please|以前交过@ fee|报退 upper limit 是@|退不退@ undecided
这笔我认定@|历史消费了@|这个额度封顶@|@还是先放放
I settle for @ now|I spent @ previously|The upper bound is @|Let us park @ for now
这笔我认@ OK|历史消费 spent @|额度封顶@ max|@先放放吧 thanks
请把@转回原卡|那单实收@|@是账上能退的金额|暂定为@吧
Send @ to the original card|They collected @|@ is available on my account|Provisionally @
请把@退回 card|那单实收@ total|账上可退@ available|暂定@ for now
"""

CAL = """
退款我确定选@|原账已付@|最多能给我退到@|对@还拿不准
My confirmed choice is @|The invoice showed @|They could give back up to @|I have doubts about @
确定 pick @|原账 paid @|最高能退到@ max|@ 我还拿不准 maybe
我就按@申请|上次成交金额@|我的退款额度还剩@|我尚未选定@
Make my claim @|The previous sale was @|My remaining allowance is @|I have yet to choose @
这次 claim @|上次成交@ total|我的 allowance 还剩@|还没选定@ yet
@请按此数返款|@是当时刷卡的金额|@是可退的最高数|@我只是随口一说
@ is what I am claiming|@ went on my card|@ is the top amount allowed|I only mentioned @ as a possibility
@就按此数 refund|@是当时 card 支出|@是最高 allowed|@只是说说 maybe
我最终要@退款|交钱时是@|规定只能退到@|@还要再斟酌
I have settled on getting @ back|It cost me @ at the time|The rules set a cap of @|I need to reconsider @
我最终要@ back|交钱时是@ paid|按 rules 上限@|@还要 reconsider
麻烦按@退还给我|票据记了@|能退的最大数是@|我在想要不要退@
Please put through @ for me|The slip listed @|The most refundable is @|I wonder whether to claim @
按@给我退 please|票据上是@ charge|最大数@ refundable|在想要不要退@ maybe
@是这次要退的数额|@是原本支付的费用|@是系统给的限度|@暂时还没定
Please credit me with @|I originally handed them @|The system permits @ at most|@ is still up in the air
@是这次要退的 sum|@是原本支付的 fee|系统 limit 是@|@还没定 for now
"""
PREFIX = (
    ("", "我这边，", "关于这笔，"),
    ("", "For me, ", "On this order, "),
    ("", "这边，", "For this 订单，"),
)


def render(template, i):
    check(template.count("@") == 1, "amount slot")
    return template.replace("@", str(10 + i) + (" yuan" if LANGS[i % 3] == "en" else "元"))


def samples(part):
    raw = {"train": TRAIN, "dev": DEV, "cal": CAL}[part]
    result = {}
    for i, line in enumerate(raw.strip().splitlines()):
        alternatives = line.split("|")
        check(len(alternatives) == len(LABELS), "quartet")
        for k, prefix in enumerate(PREFIX[i % 3] if part == "train" else ("",)):
            for j in (0, 1 + (i // 3 + k) % 3) if part == "train" else range(4):
                text = prefix + render(alternatives[j], i)
                visible = mask(normalize(text))
                key = f"{part}-{i:02}-{k}-{LABELS[j]}"
                check(visible.count("[sum]") == 1 and not any(c.isdigit() for c in visible), key)
                result[key] = visible
    n = {"train": 216, "dev": 48, "cal": 72}[part]
    check(len(result) == len({x.casefold() for x in result.values()}) == n, "duplicated " + part)
    return result
