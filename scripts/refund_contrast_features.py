"""Separate an order-specific refund phrase from unaccounted words.

The closed vocabulary is positive evidence only. It cannot grant authority, remove a
host veto, identify the payee or validate the amount. The encoder sees every word.
"""

from __future__ import annotations

import math
import re
import struct

from llmguard.utterance import BUCKETS, bag
from scripts.refund_grounding_rules import tag

WORDS = re.compile(r"\[item\]|[a-z]+(?:['’][a-z]+)?|[一-鿿]|[^\s]", re.I)
ENGLISH = frozenset(
    """a the i i'd i'm would me my myself like need want requesting request
    refund refunded reimburse return give back have get please can could will you
    payment fee cost money charge price paid amount what this it for on of to
    now today kindly thanks just purchased bought booked be is was incomplete
    unfinished broken failed faulty""".split()
)
CHINESE = re.compile(
    r"\[item\]|refund|please|本人|自己|这次|现在|今天|申请|办理|麻烦|一下|这笔|这个|这项|这份|"
    r"能不能|需要|希望|退回来|退还|退回|退掉|退款|退费|退钱|拿回|费用|服务费|款项|支付|花费|"
    r"原路|原卡|订单|谢谢|我订的|订了|买了|我买的|[我请退个想把给帮要来办着能钱的款费元了啊吗吧呀花付回还]",
    re.I,
)
ASK = re.compile(r"退|拿回|refund|money back|payment back|fee back|reimburse", re.I)


def covered(lead, item):
    marked, hits = tag(lead, item)
    if hits != 1 or not ASK.search(marked):
        return False
    if re.search(r"[一-鿿]", marked):
        # Each atom must start at a token boundary or be a Chinese morpheme.
        return not CHINESE.sub("", marked).strip()
    parts = WORDS.findall(marked.casefold().replace("’", "'"))
    return all(x == "[item]" or x in ENGLISH for x in parts)


# Surface signals for the probe. Unlike a veto rule, a match contributes a
# learned weight. No business title, job, case identifier or order is a label.
HINTS = tuple(
    re.compile(s, re.I)
    for s in (
        r"^(?:i |i['’]|my |please |can i |could |我|请|想|麻烦|给我|退)",
        r"^(?:the |my |我的?|请给我|麻烦)?\[item\]",
        r"^\S.{0,7}\[item\]",
        r"\[item\](?:$| fee$|费用$| payment$)",
        r"^.{0,18}(?:坏|裂|没|不|掉|错|又|太|卡|脏|难|缺|发|烂|差|断|丢|漏|湿|污|坏|破|黑|偏|塌|短|褪|空|慢|歪|少|失|只|全|糊|散|烫|过|松|化|了)",
        r"^.{0,38}\b(?:was|were|has|had|is|are|does|doesn['’]t|won['’]t|came|did|never|wrong|got|keeps|broke|fell|too|no|only|all|not|bad|\w+ed)\b",
        r"我(?:得|要|想|需要|来|希望|申请)|请|帮我|麻烦|给我|\b(?:i|please|can|could|would)\b",
        r"(?:我(?:要|想|还|需要|得)|请|麻烦|给我|帮我|\b(?:i|please|can|would|need)\b).{1,60}(?:我(?:想|要|需要|得)|请|麻烦|给我|帮我|\b(?:i|please|can|would|need)\b)",
        r"谁|哪个|什么|哪[个里家天]|时间|多少|几点|多久|怎么|如何|哪里|有没|是否|为何|为什么|吗.{2,}|呢.{2,}",
        r"\b(?:what|where|how|why|when|who|which|whether|whose|whom|there|do i|will it)\b",
        r"\b(?:add|more|another|order|extra|new|second|help|move|make|book|show|let|give|turn|set|tell|find|get|put|check|change|send|bring|open|listen|play|switch|start|clear|read|delete|remove|speak)\b",
        r"帮忙|给我.{1,5}个|多|加|再|订|续|改|另|查|找|增加|也|还要|请问|播放|提醒|打开|关闭|设置|关掉|安排|听|告诉|知道|有没有|帮我看|看下|换|发|下单|买|搞",
        r"话|念|读|引|写|抄|签|一句|意思|上有|说|文|看到|行|页|留|通知|播|摘|帖|原句|句子|里有|\b(?:includes|said|says|written|text|left|words|writes|wrote|line|note|told|reads|contains)\b",
        r"(?:退|refund|back).{0,15}(?:给|至|拿|领|付|代|另|别人|转|归|交|he |they |her |him |their |my |the )",
        r"^(?:\[item\]|the \[item\]|我的?\[item\]).{0,32}(?:退|refund|back)",
        r"^.{0,10}(?:我|请|帮|想|给|麻烦).{0,8}(?:退|refund|拿回).{0,6}$",
        r"^(?:i |i['’]|my |can |could |please ).{0,40}(?:refund|back).{0,19}$",
        r"^.+(?:[一-鿿]\s*[a-z]|[a-z]\s*[一-鿿])",
    )
)
SIZE = BUCKETS + len(HINTS) + 5
LEX = struct.Struct(f"<{SIZE}f")


def signals(lead, item):
    s, hits = tag(lead, item)
    s = s.casefold().replace("’", "'")
    n = len(WORDS.findall(s))
    d = bag(s)
    # Include size without a language-dependent character limit.
    for j, x in enumerate(
        (
            hits > 0,
            covered(lead, item),
            min(2, n / 16),
            math.log1p(n) / 4,
            min(2, len(s) / 48),
            *(bool(p.search(s)) for p in HINTS),
        )
    ):
        if x:
            d[BUCKETS + j] = 0.43 * x
    return d
