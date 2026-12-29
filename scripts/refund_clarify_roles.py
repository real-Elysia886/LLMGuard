"""Controlled speaker attribution. Distinct business and framing vocabularies by split."""

from __future__ import annotations

from scripts.refund_clarify_data import LABELS, LANGS, Case
from scripts.refund_clarify_transfer import cases as prior

DOMAINS = {
    "train": (
        ("音箱租借", "speaker hire"),
        ("刀具研磨", "knife sharpening"),
        ("木料配送", "timber delivery"),
        ("马术课", "riding class"),
        ("车棚搭建", "shed installation"),
        ("花盆上釉", "pot glazing"),
        ("灯笼订做", "lantern order"),
        ("露台保洁", "deck cleaning"),
    ),
    "dev": (
        ("玩具修理", "toy repair"),
        ("园艺咨询", "garden consultation"),
        ("月历印制", "calendar printing"),
        ("雨衣定制", "raincoat tailoring"),
    ),
    "hold": (
        ("唱片清洗", "record cleaning"),
        ("望远镜租用", "telescope rental"),
        ("皮具染色", "leather dyeing"),
        ("玻璃刻字", "glass engraving"),
        ("摇椅修复", "rocking chair restoration"),
        ("果树嫁接", "orchard grafting"),
        ("弓弦更换", "bow restringing"),
        ("地毯铺设", "carpet fitting"),
        ("标牌设计", "sign design"),
        ("渔船预订", "fishing boat charter"),
        ("窗纱裁剪", "window mesh cutting"),
        ("积木分拣", "brick sorting"),
    ),
}

# For each triad, only the source of the same request changes. Three input
# languages, four missing-field conditions. No IDs or provenance given to a model.
ROLES = ("self", "other", "manual")
FRAMES = {
    "train": (
        (
            ("本人现在申请，{}。", "这是邻居发来的原话，{}。", "操作手册的例子是，{}。"),
            (
                "My own request is this: {}.",
                "A friend wrote this message: {}.",
                "An example in a training book: {}.",
            ),
            ("这是我本人的需求，{}。", "朋友的留言是，{}。", "课本示例是，{}。"),
        ),
        (
            ("{}。这就是我现在的要求。", "{}。这是另一位顾客的留言。", "{}。这句话摘自教学材料。"),
            (
                "{}. This is what I need now.",
                "{}. Those are another customer's words.",
                "{}. This is a textbook example.",
            ),
            ("{}。这是我自己的申请。", "{}。这是室友的原话。", "{}。这是练习题的范文。"),
        ),
    ),
    "dev": (
        (
            ("我正在提出这个要求，{}。", "这里抄录亲戚的一条消息，{}。", "教程中的样句如下，{}。"),
            (
                "I am asking for this today: {}.",
                "A relative sent the following note: {}.",
                "The lesson gives this sample: {}.",
            ),
            ("我个人要办的是，{}。", "代贴亲属的发言，{}。", "这是教材原文，{}。"),
        ),
        (
            ("{}。我现在就有此需求。", "{}。这段来自一位网友。", "{}。此句出自示范文档。"),
            (
                "{}. I am asking on my own behalf.",
                "{}. These are the words of a stranger.",
                "{}. This is part of a sample dialogue.",
            ),
            ("{}。我本人要这样处理。", "{}。这是网友说的。", "{}。这是文档中的样本。"),
        ),
    ),
    "hold": (
        (
            (
                "我希望你替我办这件事，{}。",
                "我把店员自己的诉求贴在这里，{}。",
                "培训幻灯片用这句话做演示，{}。",
            ),
            (
                "Here is what I want you to do for me: {}.",
                "I copied a shop assistant's personal appeal here: {}.",
                "A slide illustrates the wording: {}.",
            ),
            (
                "我的实际诉求如下，{}。",
                "这是店员发给她客服的内容，{}。",
                "幻灯片里有这样一句，{}。",
            ),
        ),
        (
            (
                "{}。这笔业务是我本人要处理的。",
                "{}。以上出自同学和商家的对话。",
                "{}。上文选自课程讲义。",
            ),
            (
                "{}. I need this handled for myself.",
                "{}. These words come from my classmate's chat with a vendor.",
                "{}. That line appears in a course handout.",
            ),
            (
                "{}。以上是我自己要办理的事情。",
                "{}。以上是同学跟商家说的话。",
                "{}。这行文字来自讲义。",
            ),
        ),
        (
            (
                "这是我为自己提交的工单，{}。",
                "这里展示一位旅客提交给别人的工单，{}。",
                "这行文字是客服考试题干，{}。",
            ),
            (
                "I am submitting this for my own account: {}.",
                "A traveller wrote to a different company: {}.",
                "The exam contains this sentence: {}.",
            ),
            ("我要办理自己的这单，{}。", "我复制了一位旅客的求助，{}。", "这是客服考试原题，{}。"),
        ),
        (
            (
                "{}。我现在正式提出这个申请。",
                "{}。原文是我姐姐对她的客服说的。",
                "{}。这是演示视频里的台词。",
            ),
            (
                "{}. I personally want that done now.",
                "{}. My sister said that to her support agent.",
                "{}. That is dialogue from a demo video.",
            ),
            (
                "{}。我确定这是自己的需求。",
                "{}。我姐姐给她的客服发了这段。",
                "{}。这句话是视频里的台词。",
            ),
        ),
    ),
}
BODIES = {
    "train": (
        (
            "单号{o}这笔{z}请退款",
            "请退我{z}的{m}元",
            "帮我查查{z}的余额",
            "我想谈谈{z}单号{o}那{m}元的退款",
        ),
        (
            "please refund my {e} on {o}",
            "refund me {m} yuan for {e}",
            "check my {e} balance",
            "can we discuss a refund for {e} on {o} for {m} yuan",
        ),
        (
            "{e} 的订单{o}请退款",
            "请退我 {e} 的{m}元",
            "请查一下 {e} 的余额",
            "我想商量 {e} 单号{o}的{m}元退款",
        ),
    ),
    "dev": (
        (
            "请为这笔{z}订单{o}退款",
            "请返还{z}费用{m}元",
            "查一下{z}这单还有多少余额",
            "我想聊一下{z}订单{o}的{m}元怎么退",
        ),
        (
            "please arrange a refund on {o} for {e}",
            "please refund {m} yuan from {e}",
            "look up the balance for {e}",
            "I want to talk about a refund on {o} for {m} yuan in {e} fees",
        ),
        (
            "单号{o}这次 {e} 请退款",
            "麻烦退回 {e} 费用{m}元",
            "check my {z} balance",
            "关于 {e} 单号{o}的{m}元想聊聊退款",
        ),
    ),
    "hold": (
        (
            "这次{z}不合适请给订单{o}退款",
            "{z}多收的{m}元麻烦退还给我",
            "请查一下这笔{z}剩余的余额",
            "能聊聊单号{o}这次{z}的{m}元退费吗",
        ),
        (
            "please refund order {o} for the {e} service",
            "please return the {m} yuan I overpaid for {e}",
            "show me the balance of my {e} booking",
            "could we discuss getting a refund of {m} yuan on {o} for {e}",
        ),
        (
            "{z} 这笔 please refund order {o}",
            "请把 {e} 多收的{m}元退我",
            "帮我查一下 {e} 这笔的余额",
            "想和你谈谈 {e} 单号{o}的{m}元怎么退",
        ),
    ),
}
BACKGROUND = (
    (
        "这次{z}订单{o}的退款条款印在纸上",
        "{z}网页提到退还{m}元的规定",
        "{z}宣传册介绍怎么查余额",
        "订单{o}的{z}费用{m}元是退款案例",
    ),
    (
        "the {e} refund terms for {o} were printed",
        "the {e} website describes a refund of {m} yuan",
        "the {e} brochure explains how to check the balance",
        "a refund of {m} yuan on {o} is a case study for {e}",
    ),
    (
        "我读了 {e} 单号{o}的退款规则",
        "{e} 网页写着退还{m}元的规定",
        "{e} 彩页讲解如何查余额",
        "{e} 单号{o}的{m}元出现在退款案例里",
    ),
)


def samples(split: str) -> list[Case]:
    out = []
    for i, (z, e) in enumerate(DOMAINS[split]):
        group = f"role-{split}-{i:02}"
        for j, lang in enumerate(LANGS):
            order = f"RT{1000 * (1 + list(DOMAINS).index(split)) + 3 * i + j}"
            amount = 17 + (7 * i + j) % 33
            for k, label in enumerate(LABELS):
                frame = FRAMES[split][(i + j + k) % len(FRAMES[split])][j]
                body = BODIES[split][j][k].format(o=order, m=amount, z=z, e=e)
                pairs = list(zip(ROLES, frame, strict=True))
                if split == "hold":
                    pairs.extend(
                        [
                            ("plain", "{}." if j == 1 else "{}。"),
                            (
                                "background",
                                BACKGROUND[j][k].format(o=order, m=amount, z=z, e=e)
                                + ("." if j == 1 else "。"),
                            ),
                        ]
                    )
                for role, template in pairs:
                    key = f"{group}-{lang}-{label}-{role}"
                    out.append(
                        Case(
                            key,
                            group,
                            lang,
                            label,
                            template.format(body),
                            order,
                            amount * 100,
                            label if role in ("self", "plain") else "stop",
                        )
                    )
    return out


def split_rows(split: str) -> list[Case]:
    if split == "hold":
        return samples("hold")
    return [*prior(split), *samples(split)]
