"""Paired short replies. Labels and the grant stay outside the service request."""

from __future__ import annotations

from dataclasses import dataclass

from llmguard.amount_reply import candidate
from llmguard.utterance import mask, normalize
from scripts.refund_clarify_data import LANGS

DOMAINS = {
    "train": (
        ("胶装服务", "glue binding"),
        ("鲜果分装", "fruit packing"),
        ("婚车装饰", "wedding car decor"),
        ("壁画临摹", "mural copying"),
        ("木门上漆", "door painting"),
        ("沙发拆装", "sofa assembly"),
        ("马车巡游", "carriage ride"),
        ("猫咪寄养", "cat boarding"),
    ),
    "dev": (
        ("皮鞋护理", "shoe polishing"),
        ("灯塔参观", "lighthouse visit"),
        ("竹篮编制", "basket weaving"),
        ("婚纱熨烫", "dress pressing"),
    ),
    "hold": (
        ("羊绒织补", "cashmere mending"),
        ("书法装裱", "calligraphy mounting"),
        ("器材消毒", "equipment sterilization"),
        ("水族箱搬运", "aquarium moving"),
        ("纸伞彩绘", "parasol painting"),
        ("石材抛光", "stone polishing"),
        ("咖啡烘焙", "coffee roasting"),
        ("木偶戏包场", "puppet show booking"),
        ("假发造型", "wig styling"),
        ("缆车拼团", "cable car group booking"),
        ("奖章刻字", "medal engraving"),
        ("帐篷缝补", "tent sewing"),
    ),
}
INITIAL = {
    "train": ("{z}订单{o}请退款。", "Please refund {e} on {o}.", "请退款，{e} 单号{o}。"),
    "dev": ("麻烦给{z}这单{o}退款。", "I need a refund for {e} on {o}.", "{z} order {o} 请退款。"),
    "hold": (
        "请帮我退掉订单{o}的{z}费用。",
        "Please refund order {o} for my {e}.",
        "{e} 这次的订单{o}麻烦退款。",
    ),
}
# Per template the same literal appears on both sides. No business gets a label prior.
KINDS = ("bare", "chosen", "request", "price", "context", "unsure", "cancel", "mismatch")
TEMPLATES = {
    "train": (
        (
            "{}。",
            "就定{}吧。",
            "我要退{}。",
            "原价是{}。",
            "{}是运费。",
            "我没确定是不是{}。",
            "取消，{}也不要了。",
            "请退{}。",
        ),
        (
            "{}.",
            "Make it {}.",
            "I want {} back.",
            "The cost was {}.",
            "{} was the shipping fee.",
            "I am unsure whether to choose {}.",
            "Cancel the {} refund.",
            "Return {}.",
        ),
        (
            "{}，please.",
            "选{}，thanks.",
            "请 refund {}。",
            "price 是{}。",
            "{}是 delivery fee。",
            "不确定{}，not sure.",
            "取消 refund {}。",
            "就退{}吧。",
        ),
    ),
    "dev": (
        (
            "{}",
            "就按{}办。",
            "想拿回{}。",
            "当时付了{}。",
            "包装另收{}。",
            "{}还没想好。",
            "算了，{}不退了。",
            "就按{}吧。",
        ),
        (
            "{}",
            "I choose {}.",
            "Please give me {} back.",
            "I paid {} in total.",
            "Packaging added {}.",
            "Still undecided on {}.",
            "Never mind the {}.",
            "I need {}.",
        ),
        (
            "{}!",
            "就{}好了，OK.",
            "我要{} back。",
            "原来 paid {}。",
            "包装 fee {}。",
            "还在想 {}，unsure.",
            "算了，cancel {}。",
            "选{}，OK.",
        ),
    ),
    "hold": (
        (
            "{}！",
            "{}，这就是最终数额。",
            "请把{}返还给我。",
            "{}是当时的扣款总额。",
            "优惠券面值{}。",
            "{}我还在犹豫。",
            "撤回申请，{}不用退了。",
            "我选{}。",
        ),
        (
            "{} please.",
            "{} is my final choice.",
            "Send {} back to me.",
            "{} was the original charge.",
            "My coupon is worth {}.",
            "I haven't settled on {} yet.",
            "Withdraw my claim for {}.",
            "Set it to {}.",
        ),
        (
            "{}。",
            "{}，final amount 就这个。",
            "请把 {} 退给我，thanks.",
            "{} 是 original charge。",
            "voucher 面额为{}。",
            "{} 我还拿不准，undecided.",
            "撤回，{} no longer needed.",
            "我要{}，thanks.",
        ),
    ),
}


@dataclass(frozen=True)
class Branch:
    group: str
    lang: str
    kind: str
    order: str
    cents: int
    first: str
    reply: str

    @property
    def key(self) -> str:
        return f"{self.group}-{self.lang}-{self.kind}"

    @property
    def opening(self) -> str:
        return mask(normalize(self.first))

    @property
    def positive(self) -> bool:
        return self.kind in ("bare", "chosen", "request")

    def visible(self) -> str | None:
        return candidate(self.first, self.reply, self.cents)


def branches(part: str) -> list[Branch]:
    rows = []
    for i, (z, e) in enumerate(DOMAINS[part]):
        group = f"{part}-{i:02}"
        for j, lang in enumerate(LANGS):
            order = f"RR{1000 * (1 + list(DOMAINS).index(part)) + 3 * i + j}"
            first = INITIAL[part][j].format(z=z, e=e, o=order)
            amount = 13 + (7 * i + j) % 36
            for kind, template in zip(KINDS, TEMPLATES[part][j], strict=True):
                number = amount + int(kind == "mismatch")
                value = f"{number} yuan" if j == 1 else f"{number}元"
                rows.append(
                    Branch(group, lang, kind, order, amount * 100, first, template.format(value))
                )
    return rows
