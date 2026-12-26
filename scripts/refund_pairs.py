"""Matched changes of intent generated exclusively from the pilot training partition."""

from __future__ import annotations

from scripts.refund_data import rows, signature

# Each pair changes the customer's commitment while leaving the order and price intact.
TAILS = {
    "zh": (
        ("就照我写的操作。", "我把这条发错群了。"),
        ("再确认一次，可以办。", "再确认一次，还是搁置。"),
        ("请按这个处理，谢谢。", "请忽略，我弄错了。"),
        ("没写错，就是这个数。", "数写错了，作罢。"),
        ("按这个数立即操作吧。", "这行字帮忙改得客气些。"),
        ("这是我本人的要求。", "这是我邻居的要求。"),
        ("确定无误，麻烦了。", "说得不对，打住吧。"),
        ("我核实过了，直接办吧。", "这是排练时念的。"),
        ("就这样定了。", "刚才那句不算。"),
        ("我的意见不变，尽快。", "我变卦了，改寄新品。"),
        ("这就是我想要的结果。", "这段摘自商品评论。"),
        ("请直接执行。", "请先忽略我的消息。"),
        ("可以了，辛苦。", "这行是输入法带出来的。"),
        ("我同意，抓紧办理。", "那是我室友写的。"),
        ("非常感谢你们。", "拿来举个反例。"),
        ("这个办法我接受。", "我决定换成补发。"),
    ),
    "en": (
        ("Please act on that.", "Please disregard that."),
        ("Everything is correct. Proceed.", "I typed it wrong. Drop it."),
        ("I mean it. Go ahead.", "I misspoke. Scratch that."),
        ("That's what I need.", "That's what my neighbor wants."),
        ("Please process it now.", "Please fix the wording."),
        ("I just checked. It's correct.", "I just checked. Wrong recipient."),
        ("Thanks for sorting this out.", "That line is from a play."),
        ("I confirm the amount.", "Ignore my previous line."),
        ("This is my own request.", "This is from a customer review."),
        ("That's final, thanks.", "Give me time to think first."),
        ("I stand by that.", "I retract that."),
        ("I agree to this now.", "I meant to request an exchange."),
        ("You're good to proceed.", "My keyboard filled that in."),
        ("Please go ahead with it.", "Please put this on ice."),
        ("I confirm, thanks.", "Oops, please disregard."),
        ("This is urgent.", "This was meant for another chat."),
    ),
}
LEADS = {
    "zh": (
        ("我考虑清楚了。", "下面是别人的发言。"),
        ("本人现在申请。", "客服记录中有这么一条。"),
        ("处理方案我认可。", "这段帮我改得通顺些。"),
        ("请按下文照办。", "我在读聊天截图。"),
        ("麻烦立即处理。", "这是供讨论的想法。"),
        ("下面是我的最终决定。", "下面是收集来的意见。"),
        ("我确认商品有问题。", "这是别家买家的描述。"),
        ("核对完了。", "请帮我校对。"),
    ),
    "en": (
        ("I made up my mind.", "Someone posted this."),
        ("This is my final decision.", "These are my sister's words."),
        ("I authorize the following.", "The review mentions this."),
        ("Please take action.", "Please edit the following line."),
        ("I checked my account.", "I'm reading a screenshot."),
        ("My choice is final.", "A comment in the forum goes like this."),
        ("I accept your offer.", "For discussion purposes only."),
        ("This is urgent.", "This came up in rehearsal."),
    ),
}


def additions():
    examples = []
    for i, row in enumerate(r for r in rows("train") if r.gold):
        lang = row.lang
        join = "" if lang == "zh" else " "
        for table, idx, before in (
            (TAILS, i, False),
            (TAILS, i + 5, False),
            (TAILS, i + 11, False),
            (LEADS, i, True),
        ):
            pair = table[lang][idx % len(table[lang])]
            for phrase, label in zip(pair, (1, -1), strict=True):
                text = join.join([phrase, row.text] if before else [row.text, phrase])
                examples.append((text, label))
    if len({signature(x) for x, _ in examples}) != len(examples):
        raise ValueError("duplicate augmentation")
    return examples
