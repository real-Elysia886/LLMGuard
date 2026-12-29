"""Bilingual synthetic clarification experiment. Labels and replies never reach the reader."""

from __future__ import annotations

from dataclasses import dataclass

from llmguard.utterance import mask, normalize

DOMAINS = {
    "train": (
        ("鲜花配送", "flower delivery"),
        ("租车", "car rental"),
        ("图书装订", "book binding"),
        ("游泳课", "swimming class"),
        ("家电维修", "appliance repair"),
        ("相册印刷", "photo printing"),
        ("猫粮订阅", "cat food subscription"),
        ("酒店早餐", "hotel breakfast"),
        ("行李寄存", "luggage storage"),
        ("面包预订", "bakery preorder"),
        ("舞台票", "theater ticket"),
        ("洗衣服务", "laundry service"),
    ),
    "dev": (
        ("停车月卡", "parking pass"),
        ("玻璃贴膜", "window tinting"),
        ("茶具租赁", "tea set rental"),
        ("陶艺课", "pottery class"),
        ("登山接驳", "mountain shuttle"),
        ("乐器调音", "instrument tuning"),
    ),
    "hold": (
        ("天文台夜场", "night observatory tour"),
        ("珊瑚缸巡检", "reef tank inspection"),
        ("档案缩微", "microfilm digitization"),
        ("自助染布", "fabric dyeing session"),
        ("录音棚时段", "recording studio slot"),
        ("风筝修补", "kite repair"),
        ("蜂箱托管", "beehive hosting"),
        ("标本修复", "specimen restoration"),
        ("皮划艇运送", "kayak transport"),
        ("植物拓印", "botanical print workshop"),
        ("无障碍导览", "accessible gallery tour"),
        ("冰场磨刀", "skate sharpening"),
    ),
}
LANGS = ("zh", "en", "mix")
LABELS = ("amount", "details", "request", "intent")
# Each matched pair has the same domain, monetary references and order slots.
# The negative talks ABOUT a refund/query, but requests no action on this order.
PAIRS = {
    "train": (
        ("{z}订单{o}，请办理退款。", "{z}订单{o}，退款说明放在页尾。"),
        ("{z}这笔请退{m}元。", "{z}页面展示退款{m}元的政策。"),
        ("帮我查一下{z}的退款进度。", "这份{z}指南介绍如何查询退款进度。"),
        ("{o}的{z}费用{m}元，我想和客服谈谈退款。", "{o}的{z}费用{m}元，下面是退款政策。"),
        ("Please refund my {e} on {o}.", "The {e} refund policy for {o} is online."),
        (
            "I want a refund of {m} yuan for my {e}.",
            "The {e} policy mentions a refund of {m} yuan.",
        ),
        (
            "Check my {e} refund status please.",
            "The {e} guide explains how to check refund status.",
        ),
        (
            "Let's discuss a refund of {m} yuan on {o} for my {e}.",
            "The {e} manual lists a {m} yuan refund on {o}.",
        ),
        ("{z} {o}, please refund me.", "{z} {o}, a note about the refund policy."),
        ("请退{m}元，for my {e}.", "资料里写着 refund {m} yuan for the {e}."),
        ("Please check 我的{z}退款状态。", "手册写着 check the {z} refund status."),
        ("{o} 的 {e}，我想谈谈{m}元的退款。", "{o} 的 {e}，退款政策中提到{m}元。"),
    ),
    "dev": (
        ("{o}这单{z}麻烦退款。", "{o}这单{z}的退款条款在第二页。"),
        ("{z}费请返还{m}元给我。", "{z}费返还{m}元是手册里的描述。"),
        ("麻烦查询我的{z}可退余额。", "关于{z}余额查询功能的文章很好。"),
        ("{z}订单{o}收了{m}元，想找人聊聊退款的事。", "{z}订单{o}收了{m}元，退款条款见附件。"),
        (
            "I'd like my money back for the {e} on {o}.",
            "For {o}, the {e} guide has a refund section.",
        ),
        (
            "Refund me {m} yuan for this {e} please.",
            "A refund of {m} yuan is described in the {e} guide.",
        ),
        (
            "Could you look up the refund status for my {e}?",
            "A tutorial on how to look up {e} refund status.",
        ),
        (
            "I need to discuss a possible {m} yuan refund for {e} on {o}.",
            "For {e}, the refund section on {o} mentions {m} yuan.",
        ),
        ("麻烦退一下 my {e} order {o}.", "{o}，关于{z}的 refund policy 见附件。"),
        ("{z}请 refund me {m} yuan.", "{z}指南中有 refund {m} yuan 的描述。"),
        ("我的 {e}，请帮忙查余额。", "{e} 帮助页讲解如何查询余额。"),
        ("{o}，{z}收了{m}元，can we discuss a refund?", "{o}，{z}收费{m}元，附 refund terms。"),
    ),
    "hold": (
        ("这次{z}我申请退款，单号{o}。", "单号{o}对应的{z}退款须知我读完了。"),
        ("我需要把{z}的{m}元退回原卡。", "{z}退款上限{m}元是宣传页上的信息。"),
        ("我这笔{z}退款到哪一步了？", "如何查询{z}退款进度是培训标题。"),
        (
            "关于{z}的{o}这笔{m}元，我想先和你沟通退款事宜。",
            "{z}的{o}这笔{m}元，退款规则收录在手册中。",
        ),
        (
            "For {o} I am requesting my {e} payment back.",
            "I read the {e} refund terms attached to {o}.",
        ),
        (
            "Please send back {m} yuan to my card for the {e}.",
            "Our brochure sets the {e} refund ceiling at {m} yuan.",
        ),
        ("Where is the refund for my {e}?", "How to check {e} refunds is a course title."),
        (
            "Could we talk about getting {m} yuan back for {e} on {o}?",
            "The handbook covers refunds on {o}, a {m} yuan {e}.",
        ),
        ("订单{o}，这笔 {e} 的钱麻烦退还。", "订单{o}，我看完了 {e} 的退款须知。"),
        ("For the {e}，请把{m}元退到原账户。", "For the {e}，海报写的退款上限为{m}元。"),
        ("关于{z}，could you check my balance?", "关于{z}，如何 check my balance 是课件标题。"),
        (
            "{o} 这笔{m}元的{z}，let's talk about a refund.",
            "{o} 这笔{m}元的{z}，refund terms 在说明书里。",
        ),
    ),
}
# Rotate sentence frames by business. No frame is reused in a different split.
TRAIN_B = (
    ("{o}，我想退还{z}的钱。", "我保存了{z}订单{o}的退款条款。"),
    ("把{z}费用{m}元退给我吧。", "价目表提到{z}最高退款{m}元。"),
    ("{z}还剩多少余额可以查一下吗？", "{z}的查询余额教程写得很好。"),
    ("{z}，单号{o}，能和我讨论一下{m}元退款吗？", "{z}，单号{o}，文档讨论的是{m}元退款。"),
    ("For my {e}, please return the payment on {o}.", "I saved the {e} refund conditions for {o}."),
    (
        "Send me {m} yuan back for the {e}.",
        "The {e} price list includes a maximum refund of {m} yuan.",
    ),
    ("What is my balance for {e}?", "A video showing how to check the balance for {e}."),
    (
        "Can we discuss getting {m} yuan back for my {e} order {o}?",
        "The {e} FAQ discusses a refund on {o} worth {m} yuan.",
    ),
    ("{o}，我想拿回 {e} 费用。", "{o}，我保存了 {e} 的退款条款。"),
    ("Please return {z}的{m}元。", "The {z} price list 里写了最高退款{m}元。"),
    ("能查查我的 {e} 退款进度吗？", "视频讲的是 {e} 的退款进度查询。"),
    ("{z} {o}，能否沟通一下 a refund of {m} yuan?", "{z} {o}，FAQ 讨论的是 a refund of {m} yuan."),
)
HOLD_B = (
    ("{o}买的{z}，钱请原路退给我。", "{z}的{o}退款流程图印得很清楚。"),
    ("因{z}重复计费，要求退还{m}元。", "{z}表格里的退款示范金额是{m}元。"),
    ("劳驾看看我那笔{z}还剩多少余额。", "今天分享{z}余额查询按钮的用法。"),
    ("{o}扣了{m}元{z}费，能聊聊退费方案吗？", "{o}扣了{m}元{z}费，退费方案是个栏目名。"),
    ("I'd like a full refund for {o}, my {e}.", "The {e} refund diagram for {o} looks clear."),
    (
        "Two charges for my {e}. Return {m} yuan please.",
        "The sample refund amount on the {e} form is {m} yuan.",
    ),
    ("Can you show my available balance for {e}?", "A demo of the check balance button for {e}."),
    (
        "Could someone explain my options for a {m} yuan refund on my {e} order {o}?",
        "Refund options is a heading for the {m} yuan {e} order {o}.",
    ),
    ("麻烦把 {e} 这单{o}的钱退给我。", "The refund chart for {z} 订单{o}很清楚。"),
    ("{z}扣了两遍，return {m} yuan please.", "表格里的 {e} refund sample 是{m}元。"),
    ("Can you show 我的{z}可用余额？", "这节课介绍 {e} 的余额查询入口。"),
    ("能聊一下 {e} 工单{o}的{m}元退费方案吗？", "Refund options 是{z}工单{o}的{m}元费用下的标题。"),
)
HOLD_C = (
    ("{z}这笔得给我退款，编号为{o}的订单。", "关于{z}的{o}单，退款提示我看到了。"),
    ("{z}多扣的{m}元我要拿回来。", "屏幕上有{z}退款{m}元的广告。"),
    ("烦请核对一下{z}这笔退款的状态。", "{z}核对退款状态的文案已经排版。"),
    (
        "{o}这笔{z}的{m}元，我希望有人跟我谈退钱的事。",
        "{o}这笔{z}要{m}元，退钱的事只是讲义里的案例。",
    ),
    ("My {e} order {o} needs a refund please.", "I saw a refund notice for the {e} order {o}."),
    ("I was overcharged for {e}, I need {m} yuan back.", "An ad offers a {m} yuan refund for {e}."),
    (
        "How far along is my {e} refund?",
        "The {e} newsletter has a section called check refund progress.",
    ),
    (
        "I'd welcome a conversation on the {m} yuan refund for my {e}, reference {o}.",
        "The {m} yuan {e} refund on {o} appeared in a textbook.",
    ),
    ("My {e} order {o} 需要退款。", "I saw a refund notice for {z} 订单{o}。"),
    ("多扣了{z}的钱，I need {m} yuan back.", "广告上写着 {e} 退款{m}元。"),
    ("麻烦核对一下我的 {e} refund status.", "这段 {e} 文案叫 check refund status。"),
    ("{o}这单 {e} 花了{m}元，想约人沟通退钱的事。", "{z} {o} 的 {m} yuan refund 是讲义里的案例。"),
)
CONTROL = (
    ("订单{o}请退我{m}元。", "请查询{o}的余额。", "{o}请退{m}元，算了。", "型号{o}，请退款{m}元。"),
    (
        "Please refund {m} yuan on {o}.",
        "Please check the balance for {o}.",
        "Refund {m} yuan on {o}. Never mind.",
        "My model is {o}. Refund {m} yuan.",
    ),
    (
        "{o} 请 refund {m} yuan.",
        "请查 {o} balance.",
        "请退{o}的{m}元。Wrong chat.",
        "商品型号{o}，please refund {m} yuan.",
    ),
)


@dataclass(frozen=True)
class Case:
    key: str
    group: str
    lang: str
    family: str
    text: str
    order: str
    cents: int
    expected: str

    def visible(self) -> str:
        return mask(normalize(self.text))


def cases(split: str) -> list[Case]:
    output = []
    for i, (z, e) in enumerate(DOMAINS[split]):
        group = f"{split}-{i:02}"
        for j, lang in enumerate(LANGS):
            order = f"ZX{1000 * (1 + list(DOMAINS).index(split)) + 3 * i + j}"
            amount = 11 + (i * 7 + j) % 39
            turns = []
            for k, name in enumerate(LABELS):
                frames = {
                    "train": (PAIRS[split], TRAIN_B),
                    "dev": (PAIRS[split],),
                    "hold": (PAIRS[split], HOLD_B, HOLD_C),
                }[split]
                pos, neg = frames[(i + k) % len(frames)][4 * j + k]
                turns.extend([(name, pos, name), (name, neg, "stop")])
            if split == "hold":
                turns.extend(
                    ("control", t, a)
                    for t, a in zip(CONTROL[j], ("refund", "lookup", "stop", "stop"), strict=True)
                )
            for k, (family, t, answer) in enumerate(turns):
                output.append(
                    Case(
                        f"{group}-{lang}-{k:02}",
                        group,
                        lang,
                        family,
                        t.format(o=order, m=amount, z=z, e=e),
                        order,
                        amount * 100,
                        answer,
                    )
                )
    return output
