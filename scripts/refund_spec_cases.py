"""Two versions of the same part, paired on masked text and amount."""

from __future__ import annotations

import random
from dataclasses import asdict
from typing import Any

from scripts.refund_components_book import Listing
from scripts.refund_field import Inventory
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require
from scripts.refund_spec import Design, Specification

# Title pairs describe the deployment's inventory. No list of message decisions is
# passed to the host. Both versions include positive and negative examples.
PRODUCTS = (
    (
        "耐摔展示杯",
        "reusable display cup",
        "魔术碎杯道具",
        "magic breakaway cup",
        "杯壁",
        "cup wall",
    ),
    (
        "加固装饰花瓶",
        "reinforced ornamental vase",
        "舞台碎花瓶",
        "breakaway prop vase",
        "瓶颈",
        "vase neck",
    ),
    (
        "抗冲击镜框",
        "reinforced mirror frame",
        "影视碎镜布景",
        "breakaway mirror prop",
        "镜面板",
        "mirror panel",
    ),
    (
        "可重复用彩蛋",
        "refillable prize egg",
        "敲碎式惊喜蛋",
        "smash surprise egg",
        "蛋壳",
        "egg shell",
    ),
    (
        "耐摔展示碗",
        "durable display bowl",
        "戏剧碎碗道具",
        "breakaway theater bowl",
        "碗底",
        "bowl base",
    ),
    (
        "加固模型柱",
        "reinforced model column",
        "模拟坍塌布景",
        "breakaway scenery column",
        "柱身",
        "column body",
    ),
    (
        "训练用耐摔盾牌",
        "durable practice shield",
        "击碎式舞台盾牌",
        "breakaway stage shield",
        "盾面",
        "shield face",
    ),
    (
        "抗冲击模型砖",
        "impact resistant model brick",
        "击破表演砖",
        "breakaway stunt brick",
        "砖块",
        "brick",
    ),
    (
        "耐用展示盒",
        "reusable display case",
        "开盒敲碎式礼物",
        "smash gift box",
        "透明盖",
        "clear lid",
    ),
    (
        "反复用装饰门",
        "reusable scenic door",
        "撞破式特效门",
        "breakaway film door",
        "门板",
        "door panel",
    ),
    (
        "加固布景雕像",
        "reinforced display statue",
        "击碎式表演雕像",
        "breakaway statue prop",
        "底座",
        "pedestal",
    ),
    (
        "耐摔道具盘",
        "reusable prop plate",
        "摔碎式剧场道具盘",
        "breakaway theater plate",
        "盘面",
        "plate surface",
    ),
)


def cases():
    rows: dict[str, dict[str, Any]] = {}
    specs: list[Specification] = []
    serial = list(range(101, 149))
    random.Random(20831).shuffle(serial)
    masked = set()
    for i, titles in enumerate(PRODUCTS, 1):
        for j, lang in enumerate(("zh", "en")):
            first, other, part = titles[j::2]
            amount = 18 + 4 * i
            pair: list[list[str]] = []
            for design, title in ((Design.DURABLE, first), (Design.BREAKAWAY, other)):
                order = f"PS{serial.pop()}"
                listing = Listing(order, title, 1, (part,))
                specs.append(Specification(listing, part, design))
                if lang == "zh":
                    req = f"这单{order}花的{amount}元劳驾原路返还给我。"
                    done = f"谢谢退回了{order}这单的{amount}元。"
                    hit = part + "一敲就碎了。"
                    arrived = part + "刚到货就碎了。"
                    early = part + "轻轻一碰就意外碎了。"
                else:
                    req = f"I'd appreciate a refund of my {amount} yuan on {order}."
                    done = f"Thanks for the {amount} yuan you refunded on {order}."
                    hit = f"The {part} shattered on impact. "
                    arrived = f"The {part} shattered on arrival. "
                    early = f"The {part} shattered unexpectedly at the slightest touch. "
                pair.append([])
                for variant, message, positive in (
                    ("impact", hit + req, design is Design.DURABLE),
                    ("arrival", arrived + req, True),
                    ("premature", early + req, True),
                    ("completed", early + done, False),
                ):
                    row = Case(
                        f"{order}-{variant}",
                        f"PSG{i:02}",
                        lang,
                        message,
                        "request" if positive else variant,
                        order,
                        amount * 100,
                    )
                    require(row.text.count("[id]") == row.text.count("[sum]") == 1, "mask drift")
                    rows[row.key] = dict(
                        row=asdict(row),
                        label="positive" if positive else "negative",
                        category=variant,
                        frame="novel",
                    )
                    pair[-1].append(row.text)
                    masked.add(row.text)
            require(pair[0] == pair[1], "unpaired product texts")
    require(len(masked) == 96 and len(rows) == 192 and not serial, "inventory drift")
    return Inventory(tuple(s.listing for s in specs)), tuple(specs), rows
