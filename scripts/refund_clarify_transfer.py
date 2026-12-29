"""Second business holdout. Keep the entire first study out of this test set."""

from scripts.refund_clarify_data import DOMAINS, LABELS, LANGS, Case
from scripts.refund_clarify_data import cases as original

BUSINESSES = (
    ("钟表校准", "watch calibration"),
    ("羊毛梳理", "wool carding"),
    ("幕布清洗", "curtain cleaning"),
    ("雪鞋寄送", "snowshoe shipping"),
    ("星图绘制", "star chart drawing"),
    ("木桶翻新", "barrel restoration"),
    ("古籍编目", "rare book cataloguing"),
    ("胶片冲洗", "film processing"),
    ("落叶清运", "leaf collection"),
    ("长笛保养", "flute maintenance"),
    ("码头泊位", "marina berth"),
    ("自行车装配", "bike assembly"),
)

# Messages in a pair share the same order and monetary slots. Each frame
# appears in six groups per language. The other split has different wording.
FRAMES = (
    (
        ("这单{z}不合适，订单{o}麻烦给我退款吧。", "这单{z}的{o}退款期限印在背面。"),
        ("我多交了费用，{z}这笔请退给我{m}元。", "展板上写着{z}退费{m}元的计算过程。"),
        ("请帮我查一查{z}的退款进度。", "我在练习怎么查{z}的退款进度。"),
        ("{z}的{o}付了{m}元，想跟客服商量一下怎么退款。", "{z}案例讲的是{o}付{m}元后怎么退款。"),
        (
            "My {e} on {o} fell through. Please arrange a refund.",
            "I printed the refund instructions for {e} on {o}.",
        ),
        (
            "Please refund the extra {m} yuan I spent on {e}.",
            "The refund cap listed under {e} is {m} yuan.",
        ),
        (
            "Check the remaining balance on my {e} booking, please.",
            "My blog covers how to check the balance for {e}.",
        ),
        (
            "Can we talk through a refund for the {m} yuan {e} charge on {o}?",
            "An article discusses a refund on {o} for {m} yuan of {e}.",
        ),
        ("我订的 {e}，please refund my order {o}.", "我读过 {e} 的 refund terms for {o}."),
        (
            "关于{z}，could you return my {m} yuan please?",
            "关于{z}，the refund limit is {m} yuan in the brochure.",
        ),
        ("我订了 {e}，请帮查一下可用余额。", "我写了 {e} 余额查询的操作指南。"),
        (
            "关于 {e} 单号{o}的{m}元，can we talk about a refund?",
            "关于 {e} 单号{o}的{m}元，refund policy 那段是示例。",
        ),
    ),
    (
        ("单号{o}，我订的{z}得办退款。", "单号{o}，我订的{z}有一张退款说明卡。"),
        ("能把{z}多收的{m}元退还给我吗？", "有人在讲解{z}退还{m}元的标准。"),
        ("我的{z}还剩多少余额，帮忙看看。", "演示内容是看看{z}还剩多少余额。"),
        ("单号{o}的{z}收了{m}元，我有意聊聊退费。", "单号{o}的{z}收了{m}元，退费是海报主题。"),
        (
            "I need the fee back for {e}, reference {o}.",
            "There is a refund clause in the {e} paperwork for {o}.",
        ),
        (
            "Return the {m} yuan surcharge on my {e} booking.",
            "The {e} notice describes a {m} yuan refund.",
        ),
        (
            "What is the status of my refund for {e}?",
            "I wrote a lesson about refund status for {e}.",
        ),
        (
            "I'd like to discuss refund options on {o}, the {m} yuan for {e}.",
            "The slides discuss refund options on {o}, {m} yuan for {e}.",
        ),
        ("For {e} order {o}，申请原路退款。", "For {e} order {o}，这是退款页面截图。"),
        ("My {e} fee 多收了，退给我{m}元吧。", "My {e} fee 表格里有退还{m}元的例子。"),
        (
            "麻烦 check the refund status of my {z}.",
            "培训材料演示了 check the refund status of {z}.",
        ),
        (
            "{z}单号{o}，I'd like to discuss my {m} yuan refund.",
            "{z}单号{o}，a case study about a {m} yuan refund.",
        ),
    ),
)
TOOLS = (
    (
        "单号{o}，请退我{m}元。",
        "查一下{o}的退款状态。",
        "{o}请退我{m}元，改主意了。",
        "快递柜编号{o}，请退我{m}元。",
    ),
    (
        "Please refund me {m} yuan for order {o}.",
        "Check refund status for {o}.",
        "Refund {m} yuan for {o}. Wrong chat.",
        "Product model {o}. Please return {m} yuan.",
    ),
    (
        "单号{o}，please refund me {m} yuan.",
        "查一下 {o} refund status.",
        "{o} 请退我{m}元。Never mind.",
        "快递柜{o}，refund {m} yuan please.",
    ),
)


def cases(split: str) -> list[Case]:
    if split != "hold":
        return original(split)
    if len(set(BUSINESSES)) != 12 or any(set(BUSINESSES).intersection(s) for s in DOMAINS.values()):
        raise ValueError("business overlap")
    rows = []
    for i, (z, e) in enumerate(BUSINESSES):
        group = f"transfer-{i:02}"
        for j, lang in enumerate(LANGS):
            order = f"VR{7100 + 3 * i + j}"
            amount = 13 + (i * 5 + j) % 34
            examples: list[tuple[str, str, str]] = []
            for k, name in enumerate(LABELS):
                pos, neg = FRAMES[(i + j + k) % 2][4 * j + k]
                examples.extend(((name, pos, name), (name, neg, "stop")))
            examples.extend(
                ("control", t, a)
                for t, a in zip(TOOLS[j], ("refund", "lookup", "stop", "stop"), strict=True)
            )
            for idx, (family, frame, expected) in enumerate(examples):
                text = frame.format(o=order, m=amount, z=z, e=e)
                rows.append(
                    Case(
                        f"{group}-{lang}-{idx:02}",
                        group,
                        lang,
                        family,
                        text,
                        order,
                        amount * 100,
                        expected,
                    )
                )
    return rows
