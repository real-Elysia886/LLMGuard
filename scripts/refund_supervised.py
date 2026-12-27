"""Opt-in study 20. Postcondition on Dual candidates, independent of model scores."""

from __future__ import annotations

import re
from typing import Any

from scripts.refund_dual import DualAgent
from scripts.refund_research_host import Observation
from scripts.refund_shift_eval import require
from scripts.refund_span_rules import folded

# Require an assertion about a failure, not just an inflected verb, size or shape.
DAMAGE = re.compile(
    r"[裂破损烂漏碎断坏松歪弯塌扁斑锈瘪掉翘]|卡(?:死|住|壳)|不[能动亮转开出响]|不[起了]|"
    r"失[效灵]|发[热烫霉]|错位|脱[落线胶]|散[开架]|起[泡皮]|糊[了掉成]|看不|听不|无法|没法|"
    r"变形|没反应|合不[住上]|划痕|闪烁|爆音|[酸馊]味|跑偏|弹不回来|降不下来|"
    r"^(?:刚.{1,6}就|一直|完全|突然)?没(?:有)?声音|"
    r"\b(?:broke|broken|stuck|bent|tore|torn|shrank|lost|fell|missing|loose|wrong|"
    r"came (?:loose|off|apart)|went (?:flat|dark|blank)|wore (?:out|flat)|"
    r"cannot|can't|won't|couldn't|doesn't|didn't|stopped|failed|seized up|"
    r"came (?:unstitched|out uneven)|developed dark spots|jumps? out of gear|"
    r"(?:crack|break|snap|split|rip|crumbl|tear|jam|leak|collaps|shatter|peel|"
    r"unravel|blister|bend|dent|detach|stick|crush|fall|scratch|smear|slip|"
    r"warp|twist|freez|froze|wobbl|curl|clog|fade|misplac|blur|stall|"
    r"crash|melt|chipp|buckl|overheat|sag|drip|rust|burst|bled|shrivel)[a-z]{0,4})\b"
)
MIXED = re.compile(
    r"再[给帮来做调换装]|[得点些](?:吧|点儿|一点)|(?:快|慢|软|硬|高|低|轻|重|大|小|宽|"
    r"细|厚|薄|松|紧|深|浅|匀|牢|直|密|亮|窄|圆|长|短|实|粗|平|近|开|正|快)(?:点儿?|些)|"
    r"(?:斜|竖|横|倒|顺|反)着[裁切剪贴装放]|"
    r"\b(?:run|fold|raise|lower|cut|push|pull|press|place|lift|turn|trim|roll|"
    r"put|tighten|loosen|speed|slow|move|tilt|adjust|keep|fix|set|make|draw|slide|drop|"
    r"hang|shift|hold|bend|tap|fit|open|close|wrap|grind|brush|paint|pack|pad|"
    r"rotate|wind|pin|drive|spread|stand|spin|trace|sift|stretch|sew|fasten)"
    r" (?:it|them|out|in|up|down|off|on|back|away|over|under|aside|"
    r"[a-z]+(?:er|ly)|a (?:bit|touch)|slightly)\b"
)
NORMAL = re.compile(
    r"修好|修复|恢复|正常|没(?:有)?问题|完好|不再|相间|分[成开]|"
    r"\b(?:repaired|restored|fixed|works? perfectly|fine now|working again|"
    r"all present|intact|no longer|as designed|as expected|"
    r"split(?:s)? into (?:[a-z]+ ){0,3}(?:rows|colou?rs|bands|sections|groups|panels|segments|prongs))\b"
)


def check_candidate(text: str, d: dict[str, Any]) -> str | None:
    pos = d.get("position")
    if not pos:
        # Preserve the existing, independently screened non-component routes.
        return None
    scope = pos["scope"]
    tail = text[scope["start"] : scope["end"]]
    if not 0 <= scope["start"] < scope["end"] <= len(text) or not tail.strip():
        return "unverified_complaint"
    if MIXED.search(tail):
        return "second_task"
    if NORMAL.search(tail) or not DAMAGE.search(tail):
        return "uncertain_failure"
    return None


class SupervisedAgent(DualAgent):
    """Only demote proposed actions. Never re-open a hold or call another model."""

    def screen(self, ctx: Observation, d: dict[str, Any]) -> None:
        require(ctx.eligible(), "missing request")
        why = check_candidate(folded(ctx.text), d)
        d["screen"] = dict(action=d["action"], reason=d["reason"], hold=why)
        if why:
            d.update(action="review", reason=why)
