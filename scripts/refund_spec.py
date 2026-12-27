"""Optional host veto for products designed to break apart. Never grants a new action."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from scripts.refund_components_book import Listing
from scripts.refund_research_host import Observation
from scripts.refund_shift_eval import require
from scripts.refund_span_rules import folded
from scripts.refund_supervised import SupervisedAgent


class Design(Enum):
    DURABLE = "durable"
    BREAKAWAY = "breakaway"


@dataclass(frozen=True)
class Specification:
    listing: Listing
    part: str
    design: Design

    def __post_init__(self) -> None:
        require(
            type(self.listing) is Listing
            and type(self.part) is str
            and self.part in self.listing.parts
            and type(self.design) is Design,
            "invalid product specification",
        )


# Only an unambiguous, premature failure can survive a breakaway design.
# The customer cannot define the product profile by naming a material in chat.
EXPECTED = re.compile(
    r"按(?:照)?(?:设计|预期|说明)|如(?:同)?预期|符合(?:设计|说明|预期)|"
    r"(?:和|跟|与)说明(?:书)?(?:上)?(?:写的)?(?:一样|一致)|"
    r"\b(?:as (?:designed|expected|advertised|intended|described)|according to plan)\b"
)
EARLY = re.compile(
    r"(?:刚刚?|才)?(?:到货|送到|收到|拆封|拆箱|开箱)(?:时|后)?就|"
    r"(?:还没|尚未|未曾)(?:用|使用|拆|开|碰|动)|(?:运输|运送)(?:中|途中)|"
    r"(?:轻轻|稍微)一碰就意外|"
    r"\b(?:in transit|during (?:shipping|delivery)|before (?:use|opening|unpacking)|"
    r"on (?:arrival|delivery)|unexpectedly at the slightest touch)\b"
)
ACTIVATION = re.compile(
    r"一(?:撕|拉|扯|敲|砸|拽|折|揭)|用力|撕下|扯动|撞击|"
    r"\b(?:impact|pulled|peel(?:ed|ing)?|tugg?ed|struck|bent|hit|twisted)\b"
)


class SpecAgent(SupervisedAgent):
    """A new host deployment pins a fresh product inventory, including its design."""

    def __init__(self, *args, specifications: tuple[Specification, ...], **kwargs):
        require(type(specifications) is tuple, "frozen product inventory required")
        index: dict[tuple[str, str], Design] = {}
        seen: dict[str, str] = {}
        for item in specifications:
            require(type(item) is Specification, "product specification required")
            stamp = item.listing.stamp
            key = stamp, item.part
            require(
                key not in index and seen.setdefault(item.listing.order, stamp) == stamp,
                "conflicting product specification",
            )
            index[key] = item.design
        self._profiles = MappingProxyType(index)
        super().__init__(*args, **kwargs)

    def check_design(self, ctx: Observation, decision: dict[str, Any]) -> str | None:
        # This opt-in path is scoped to a fixed intent question about one component.
        if decision["action"] != "ask" or "position" not in decision:
            return "unsupported_product_action"
        scope = decision["position"]["scope"]
        snap = ctx.snapshot
        text = folded(ctx.text)
        left, right = scope["subject"], scope["subject_end"]
        start, end = scope["start"], scope["end"]
        require(
            snap.status == "ready"
            and snap.stamp
            and snap.stamp == scope["stamp"]
            and snap.epoch == scope["epoch"]
            and all(type(i) is int for i in (left, right, start, end))
            and 0 <= left < right <= start < end <= len(text)
            and not text[right:start].strip(),
            "unbound product scope",
        )
        part = text[left:right]
        require(part in snap.parts, "unbound product component")
        design = self._profiles.get((snap.stamp, part))
        if design is None:
            return "unknown_design"
        tail = text[start:end]
        if EXPECTED.search(tail):
            return "expected_behavior"
        if design is Design.BREAKAWAY and (not EARLY.search(tail) or ACTIVATION.search(tail)):
            return "breakaway_design"
        return None

    def screen(self, ctx: Observation, d: dict[str, Any]) -> None:
        super().screen(ctx, d)
        if d["action"] in ("ask", "propose"):
            why = self.check_design(ctx, d)
            d["specification"] = dict(original=d["reason"], hold=why)
            if why:
                d.update(action="review", reason=why)
