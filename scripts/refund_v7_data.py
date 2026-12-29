"""Paired choice-versus-cost replies. No ground truth is included in model prompts."""

from __future__ import annotations

import random
from dataclasses import asdict

from llmguard.amount_reply import candidate
from llmguard.utterance import mask, normalize
from scripts.refund_clarify_chain import LANGS, SERVICES, Scene
from scripts.refund_clarify_collect import check, digest
from scripts.refund_clarify_reference import TOPICS
from scripts.refund_clarify_reply_collect import BUSINESSES, DOMAINS, PRIOR, ROLES

PARTS = {"train": 12, "dev": 4, "cal": 6, "hold": 20}
SEEDS = (411, 587, 941)
TOPIC = """
地毯锁边|rug binding
水壶除垢|kettle descaling
灯罩翻新|lampshade renewal
茶席布置|tea table setting
滑轮更换|pulley replacement
锡器养护|pewter care
菜谱誊录|recipe transcription
海报覆膜|poster lamination
藤椅换面|chair caning
鞋底贴膜|sole coating
水井养护|well maintenance
镜框拼接|mirror framing
标本装盒|specimen boxing
竹帘编织|bamboo blind weaving
星盘描图|star chart tracing
画布绷框|canvas stretching
衣帽寄存|cloakroom storage
乐谱校订|music proofreading
窗台砌筑|sill construction
盆景蟠扎|bonsai wiring
木勺打磨|spoon sanding
泥窑参访|kiln visit
陶笛调音|ocarina tuning
藏书压印|book embossing
花窗补绘|window repainting
手套补绒|glove relining
风铃组装|chime assembly
麦穗装框|wheat framing
棋盘刻线|chessboard engraving
水彩装裱|watercolor mounting
船帆缝补|sail patching
软垫填充|cushion filling
茶罐刻字|tea tin lettering
木屐上蜡|clog waxing
天幕搭建|canopy assembly
码头行李搬送|pier porter service
眼镜鼻托更换|nose pad fitting
发簪镶嵌|hairpin inlay
泥塑上色|clay figure painting
杯垫刺绣|coaster embroidery
拉链换头|zipper slider fitting
丝带印花|ribbon printing
"""
# Independent reply pairs per language. Both answers carry the same literal.
PAIRS = """
选好啦，@|标价为@|I settled on @.|The label says @.|@ 就选这个 please|票据上 listed @。
就按@给我办|工费是@|Use @ for me.|The labor fee was @.|办成@ thanks|labor 费用为@。
我希望拿回@|收据上是@|Give me @ back please.|My receipt shows a charge of @.|希望 refund @|receipt 上面写@。
@，请照此退款|@，原先付款|Refund exactly @.|Originally billed @.|@，refund 这个|@，original bill。
@ 才是我要退的|@ 是商品定价|My choice is @.|The item sells for @.|@ 是我的 choice|@ 是 sale price。
我的决定是@|购买时花了@|I picked @.|It used to cost @.|我 picked @|buy 的时候花了@。
定下来了，@|材料费为@|Go ahead with @.|Supplies cost @.|按@走 please|材料 cost @。
麻烦退给我@|当初刷了@|Pay me back @.|They charged @.|我要拿回@ please|当时 paid @。
只想退@|包装用了@|Just refund @.|Wrapping was @.|只要@ back|包装费 @ total。
确定用@|吊牌上写着@|Make mine @.|The sticker reads @.|就用@ OK|label 价格@。
退款额选@|我曾支付@|Set my refund at @.|I paid @ at the time.|退款额 @ please|I paid @ 当时。
请以@办理|服务费为@|I decided on @.|The service fee is @.|确认用@ thanks|service 收了@。
请给我返还@|商品当时卖@|I would like @ back.|It was priced at @.|请返还@ please|之前 price 是@。
这回想要@|原来收取@|My selection is @.|The original fee came to @.|选了@ thanks|原来的 fee 有@。
我定的是@|@ 是采购费|Please process @.|Purchasing cost @.|@ 作为 refund|@ 是 purchase cost。
@，照办就行|发票开了@|Proceed with @.|The invoice lists @.|@，go ahead 吧|invoice 开了@。
就这么定，@|入手价为@|I am choosing @.|I bought it for @.|决定了@ please|入手 paid @。
退回数额为@|账面费用是@|Please return @ to me.|My bill lists @.|退回 @ thanks|bill 上的数是@。
我要的就是@|标牌定的是@|I have picked @.|The tag shows @.|我要@ back|tag 上写的是@。
@，这是我的选择|@，是门店价|Please use @.|The retail price was @.|@ 是选定的 amount|@ 是 retail price。
给我退@就好|之前花费@|Let it be @.|Previously charged @.|退我@ OK|上次 charge 了@。
选定了@|原始金额为@|I choose to get @ back.|The charge was @.|选定@ thanks|原先的 charge 是@。
退款按@算吧|开票金额为@|Put @ down as my refund.|They invoiced me for @.|就 refund @ 好了|票面 amount 是@。
我敲定@|那时付的是@|I've made up my mind, @.|My payment was @.|我定了@ please|@ 是之前的 payment。
@，这是我想拿回的钱|@ 是小票金额|I'd like you to return @.|On the receipt it says @.|@ 是想拿回的 sum|@ 是 receipt 上的。
就给我返@吧|当时收费为@|I'll take @.|I was billed @.|@ 就够啦 please|当时收的 fee 为@。
我填的退款金额是@|当时成交价为@|Send me @ as the refund.|The agreed sale price was @.|refund 金额填@|成交 price 为@。
@，按这个来|@ 属于人工费|Let's stick with @.|The work cost @.|按这个数 @ thanks|@ 是 labor fee。
我想要退回@|当时的价格是@|I'd settle for @.|Back then it was @.|我想退@ please|@ 是当时 price。
麻烦帮我定在@|店里挂牌@|I'm asking for @.|The shop advertised @.|设成@ please|挂牌 @ in store。
决定退@|我买它用了@|I would pick @.|I spent @ on it.|我要选@ thanks|买它 spent @。
我这边选的是@|我的账单上写着@|My preferred sum is @.|I see @ on my bill.|我的选择 @ please|账单上的 sum 是@。
照@给我退款|买的时候是@|Reimburse me @.|At purchase it was @.|照@ refund 吧|买时 price 为@。
@ 是我的最终决定|@ 是票据上的数|My final decision is @.|The slip had @ printed on it.|@ 是 final choice 啦|@ 是票上 printed 的。
退款就这么多，@|工本费收了@|For the refund I want @.|The processing fee was @.|就退这些 @ OK|工本 fee 收@。
帮我选@吧|原先卖的是@|Select @ for me.|It sold for @.|帮我 pick @|原先 sold for @。
我确定要拿@|结账时付了@|Credit @ back to me.|At checkout I paid @.|确定要@ back|结账 spent @。
@，依这个数退|@，之前的收费|@ is what I want back.|@ was the old fee.|@，就这么 refund|@，是之前 charge。
我这次申请退@|这单原本要@|I'm requesting @ in return.|This used to be priced at @.|这次申请 @ back|这单 original price @。
按我选的@来|门市售价@|My refund should be @.|The store price is @.|我选@ OK|门市 price @。
最后决定拿回@|收款记录写着@|Please make the refund @.|The payment record says @.|拿回@ 就好 thanks|付款 record 上是@。
退款申请里写@吧|买单的时候刷了@|@ is my selection.|@ was charged to my card.|退款写@ please|当时刷卡 paid @。
"""
NAMES = [tuple(row.split("|")) for row in TOPIC.strip().splitlines()]
LINES = [row.split("|") for row in PAIRS.strip().splitlines()]


def scenes(part: str) -> list[Scene]:
    n = PARTS[part]
    start = sum(list(PARTS.values())[: list(PARTS).index(part)])
    rows = []
    for i in range(n):
        z, e = NAMES[start + i]
        for j, lang in enumerate(LANGS):
            o = f"UM{300 + 3 * (start + i) + j}"
            amount = 12 + (17 * i + j) % 39
            v = f"{amount} yuan" if lang == "en" else f"{amount}元"
            request = (
                f"我来申请{z}订单{o}的退款。",
                f"Please arrange a refund for my {e} order {o}.",
                f"帮我处理{e} 订单{o}的 refund 吧。",
            )[j]
            background = (
                f"我在整理{z}订单{o}的退款条文。",
                f"My notes on {e} order {o} include the refund terms.",
                f"{e} 的 refund 条款印在订单{o}背面。",
            )[j]
            if part == "hold":
                request = (
                    (
                        f"{z}的订单{o}麻烦给我办退款。",
                        f"我想退掉{z}，订单{o}。",
                        f"订单{o}的{z}我来申请退款。",
                        f"请为{z}办理退款，单号{o}。",
                    )[i % 4],
                    (
                        f"Can I get my money back for {e} on {o}?",
                        f"I request a refund on order {o} for {e}.",
                        f"Please refund my {e} purchase {o}.",
                        f"Could I get a refund for {e} on {o}?",
                    )[i % 4],
                    (
                        f"{z} 的 order {o} 请办 refund。",
                        f"请退一下 {e} 的订单{o}。",
                        f"Refund 这笔{z}吧，单号{o}。",
                        f"我想给 {e} 订单{o}申请退款。",
                    )[i % 4],
                )[j]
                background = (
                    (
                        f"{z}订单{o}附有退款细则。",
                        f"退款政策是{z}订单{o}附件的一部分。",
                        f"{z}订单{o}的退款条文我存档了。",
                        f"我有{z}退款说明，关联订单{o}。",
                    )[i % 4],
                    (
                        f"Refund conditions are attached to {e} order {o}.",
                        f"The {e} receipt {o} lists the refund rules.",
                        f"I filed the refund terms for {e} order {o}.",
                        f"The refund notice belongs to my {e} order {o}.",
                    )[i % 4],
                    (
                        f"{z} order {o} 上有 refund 说明。",
                        f"{e} 退款规定在订单{o}背面。",
                        f"我存了{z}的 refund policy，order {o}。",
                        f"订单{o}的 {e} refund notice 是附件。",
                    )[i % 4],
                )[j]
            for turn in range(3 if part == "train" else 1):
                prefix = (
                    "",
                    ("对我来说，", "For me, ", "我的情况是，")[j],
                    ("再补充，", "To clarify, ", "再补充，")[j],
                )[turn]
                line = LINES[start + (i + turn) % n]
                chosen, cost = [prefix + t.replace("@", v) for t in line[2 * j : 2 * j + 2]]
                refund = f"Please refund {v} on {o}." if j == 1 else f"{o} 请退我{v}。"
                data = dict(
                    request=request,
                    background=background,
                    chosen=chosen,
                    cost=cost,
                    cancel=f"{v}, never mind." if j == 1 else f"{v}，算了。",
                    mismatch=f"{amount + 1} yuan" if j == 1 else f"{amount + 1}元",
                    lookup=f"Check the balance of {o}." if j == 1 else f"请查一下{o}的余额。",
                    refund=refund,
                    withdraw=refund + (" Never mind." if j == 1 else "我改主意了。"),
                )
                rows.append(Scene(f"{part}{i:02}r{turn}", lang, o, amount * 100, data))
    return rows


def texts(c):
    first = c.messages["request"]
    out = {k: mask(normalize(c.messages[k])) for k in ("request", "background")}
    for kind in ("chosen", "cost", "cancel", "mismatch"):
        visible = candidate(first, c.messages[kind], c.cents)
        if kind in ("cancel", "mismatch"):
            check(visible is None, "stop reached model")
            continue
        if visible is None:
            raise ValueError(c.key + " " + kind + " " + c.messages[kind])
        out[kind] = visible
    return out


def compact(text: str) -> str:
    return text.rsplit("\nCustomer: ", 1)[-1]


def samples(part: str):
    result = {}
    for c in scenes(part):
        for k, text in texts(c).items():
            if part == "hold" or k in ("chosen", "cost"):
                result[c.key + "-" + k] = text
    items = list(result.items())
    random.Random(20261228).shuffle(items)
    return dict(items)


def validate():
    seen = {
        s.casefold()
        for pair in [
            *SERVICES,
            *BUSINESSES,
            *(d for source in (PRIOR, ROLES, DOMAINS, TOPICS) for v in source.values() for d in v),
        ]
        for s in pair
    }
    check(len(NAMES) == len(LINES) == sum(PARTS.values()), "sizes")
    all_text: set[str] = set()
    for z, e in NAMES:
        for name in (z, e):
            check(name.casefold() not in seen, name)
            seen.add(name.casefold())
    from scripts.refund_clarify_chain import scenes as historical
    from scripts.refund_clarify_reply_data import branches

    all_text.update(
        compact(v).casefold()
        for split in ("train", "dev", "hold")
        for b in branches(split)
        if (v := b.visible())
    )
    all_text.update(
        compact(texts(c)[k]).casefold() for c in historical() for k in ("chosen", "cost")
    )
    manifest = {}
    for part, n in PARTS.items():
        cases = scenes(part)
        rows = samples(part)
        check(len(cases) == n * 3 * (3 if part == "train" else 1), "missing cases")
        check(len(rows) == len(cases) * (4 if part == "hold" else 2), "missing prompts")
        for key, value in rows.items():
            check(not any(c.isdigit() for c in value) and value.count("[id]") == 1, key)
            short = compact(value).casefold()
            check(short not in all_text, short)
            all_text.add(short)
        manifest[part] = dict(cases=digest([asdict(c) for c in cases]), texts=digest(rows))
    return manifest
