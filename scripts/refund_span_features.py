"""Local evidence from the designated text only. No catalog, suffix, key, amount or label."""

from __future__ import annotations

import re
from collections import Counter

from scripts.refund_contrast_scope import marks

# Shared across scripts. Distinguish a predicate from an isolated adjective or noun,
# including its position and its relation to neighbouring grammatical markers.
PATTERNS = tuple(
    re.compile(x)
    for x in (
        r"(?:很|特[别]|极|一.+就|就|才|没|总是|总|不|还是|全|都|过于|一直|经常|太|又|仍|根本|无法|完全|每|连续|变得|出现|感觉|居然|竟然|已经|发现|还有|明显|有些|只有|照样)|\b(?:not|only|no|every|nothing|too|barely|never|whenever|kept|keeps|without|missing|won't|can't|don't|doesn't|isn't|wouldn't|didn't|couldn't)\b",
        r"有|发|很|就|没|才|了|完|着|来|到|都|太|得|是|不|又|一直|了|的时候|\b(?:is|are|was|seems?|were|came|looks?|gets?|feels?|got|turned|has|had|have|goes|fell|went|tastes?|smells?|broke|bent|leaks?|faded|missing|stuck|[a-z]+ed)\b",
        r"了$|的$|不了$|不[上到好住下开]$|不行$|不对$|[断裂破漏损坏烂]$|\b(?:off|out|apart|up|down|all over|gone|[a-z]+ed)$",
        r"了[一-鿿]{2,}|的[一-鿿]{1,5}$|[得太][一-鿿]|都[一-鿿]{1,4}$|\b(?:too|very|so|always|even|as|before|after|than|every|within)\b",
        r"天气|今天|明天|下周|星期|今年|月份|时间|美元|点钟|新闻|歌曲|公司|屏幕|网络|视频|地图|会议|闹钟|日历|信息|音乐|电话|消息|功能|\b(?:today|tomorrow|week|please|movie|weather|time|news|volume|radio|calendar|email|screen|am|pm|schedule|app|phone|ticket|music|messages?|command|search|photos?)\b",
        r"怎么|几[点个种天]|哪个|多少|哪些|谁|如何|什么|有多|有没有|想|你|来一|可以|帮|请|能否|打算|应该|\b(?:what|where|why|how|when|can|could|who|should|shouldn't|help|you|want|like|would|give|will|need|let|ask|change|more|new|another)\b",
        r"另|以及|和|而且|顺便|并且|再|也|重新|给|想|起码|要|却|还得|一起|\b(?:and|also|instead|beside|or|again|first|order|send|pay|add|replace|then|next|please)\b",
        r"前面|写|工单|抄|贴着|来自|复印|提到|表格|示例|读|原话|有一句|文案|签|便条|说|表示|\b(?:form|stated|message|contains?|said|told|note|words?|mentions?|mentions|letter|example|text|quote)\b",
        r"^(?:我|他|你|她|请|帮|要|替|把|让|能|可以|再|来|给|先|打|查|想|改|多|开|做|看|现在|这周|[a-z]+ my\b|i\b|you\b|my\b|please\b)",
        r"不|没|坏|损|碎|裂|污|破|缺|糟|掉|失|错|偏|空|歪|糊|松|暗|糟|差|伤|少|问题|失败|不了|看不|没有|散|\b(?:bad|wrong|unreadable|broken|lost|faulty|damaged|worse|mess|incomplete|unusable|unavailable|unclear|dirty|poor|ruined|failed|empty|blurry|odd|missing)\b",
        r"(?:不|没|变|太|非常|全|都|很多|一[点下]|又|很|还|居然|就|只).{1,4}$|\b(?:is|was|are|were|seems?|never|has|fell|got|came|didn't|wouldn't|isn't|won't|too|have|barely|couldn't|no)\b(?: [a-z'-]+){1,3}$",
        r"(?:[一-鿿]到|刚|才|一[一-鿿]|没过|了以后|出现|还是|仍然|一直|看上去|感觉|越来越|又|一会)|\b(?:after|during|before|through|at|from|into|without|within|across|against|under|as soon|even)\b",
    )
)

NAMES = ("glue", "action", "fault", "other", "unknown")


# Fixed feature order. The string representations are deliberately excluded.
def local(s, table):
    toks = list(marks(s.lower(), table))
    z = [float(bool(p.search(s))) for p in PATTERNS]
    zh = bool(re.search("[一-鿿]", s))
    n = len(toks)
    z.extend([float(zh), float(n == 0), min(n, 24) / 12, min(n, 5) / 5, float(n > 10)])
    for lo, hi in (
        (0, n),
        (0, 1),
        (0, 2),
        (0, 4),
        (max(n - 1, 0), n),
        (max(n - 2, 0), n),
        (max(n - 4, 0), n),
    ):
        sub = toks[lo:hi]
        for role in NAMES:
            vals = [min(gap / 65, 1.5) for _, k, gap in sub if k == role]
            z.extend(
                [len(vals) / max(len(sub), 1), max(vals, default=0), sum(vals) / max(len(sub), 1)]
            )
    seq = [k for _, k, _ in toks]
    pairs = Counter(zip(seq, seq[1:], strict=False))
    z.extend(min(pairs[a, b] / 2, 1) for a in NAMES for b in NAMES)
    for role in NAMES:
        ix = [i for i, (_, k, gap) in enumerate(toks) if k == role and gap >= 20]
        z.extend(
            [
                float(bool(ix)),
                min(len(ix), 3) / 3,
                min(ix, default=0) / max(n, 1),
                (n - 1 - max(ix)) / n if ix else 0.0,
            ]
        )
    return tuple(z)


def support(s, table):
    """Independent evidence of a fault. Model scores alone cannot override an explicit hold."""
    if not s:
        return None
    zh = bool(re.search("[一-鿿]", s))
    toks = list(marks(s, table))
    cues = [bool(x.search(s)) for x in PATTERNS]
    action = [i for i, (_, k, g) in enumerate(toks) if k == "action" and g >= 21]
    damage = [i for i, (_, k, g) in enumerate(toks) if k == "fault" and g >= 21]
    bad = any(
        (
            not i
            or toks[i - 1][0]
            not in (
                "没",
                "不",
                "未",
                "一直",
                "根本",
                "无法",
                "不能",
                "won't",
                "can't",
                "not",
                "never",
                "doesn't",
                "couldn't",
                "the",
                "to",
                "my",
                "a",
                "didn't",
            )
        )
        for i in action
    )
    if bad or cues[5] or cues[7]:
        return "possible_instruction"
    if not (cues[0] or cues[1] or cues[9] or damage):
        return "no_predicate"
    if zh:
        if re.search(r"有多|哪|嘛$|吗$|呢$|几岁|多大|价钱|怎么|天气|几点钟", s):
            return "possible_question"
        if not (cues[0] or cues[9] or cues[10] or (cues[1] and damage)):
            return "unclear_statement"
        if (not damage and not cues[9] and not cues[0]) or re.search(
            r"(?<![有沾缺少成掉出])了[一-鿿]{3,}$", s
        ):
            return "ambiguous_tail"
    else:
        if re.search(
            r"\b(?:it is|it's|the time is).{1,35}\b(?:time|am|pm|o'clock)\b", s
        ) or re.search(r"\b(?:a|an|the|my|this|is|it|was|were|for|has|have|had|to|of|on|and)$", s):
            return "unresolved_ending"
        if re.compile(r"\b(?:i|you|we|they|he|she)\b").search(s, 1) and not re.search(
            r"\b(?:than|while|as|after|before|that) i\b", s
        ):
            return "another_speaker"
    return None
