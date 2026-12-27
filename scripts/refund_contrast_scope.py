"""Account for the request tail and inspect only its remaining description for other actions."""

from __future__ import annotations

import re

from scripts.refund_contrast_features import ASK, ENGLISH, WORDS, covered
from scripts.refund_contrast_lexicon import LABELS
from scripts.refund_grounding_rules import tag

# A sequence of request words by itself is not sufficient to start a dialogue.
# Its only use is to identify the preceding complaint. The full lead goes to Q8.
PAY = ENGLISH.difference("is was incomplete broken faulty failed unfinished".split()) | frozenset(
    "that some really do may am purchase ask fees service refunding claim".split()
)
ZH_PAY = re.compile(
    r"(?:决定|下单的|我订|是|拿回来|原路|本人|自己|这次|申请|办理|麻烦|帮忙|一下|这笔|这单|这份|这个|这项|"
    r"能不能|需要|希望|可以|退回来|退还|退回|退掉|退款|退费|退钱|拿回|要回|费用|服务费|款项|"
    r"支付|花费|回去|回来|现在|今天|谢谢|这钱|这款|[你您我求请退个想把给帮要办来得能钱的款费"
    r"元还啊吧呀吗呢这笔下只就着])"
)
PART = re.compile(r"\[item\]|[a-z]+(?:'[a-z]+)?|[一-鿿]|[^\s]")
NOISE = re.compile(
    r"引用|转述|读到|这样写|内容|包含|描述|英文|翻译|哪|什么|为何|多久|多少|几点|时间|怎么|如何|为什么|谁|再|也要|换|加|另|还要|还想|还需|"
    r"能不能|想要|预定|提醒|麻烦|帮|请|我想|我要|我们|你|您|开个|多发|给我|需要|能否|来个|查询|"
    r"送个|下单|重做|改|转给|一起|之后再|如果|要是|先|假如|可能|等到|才退|否则|等我|"
    r"万一|[吗呢]|帮忙|打算|拿个|添|重来|报修|第二|允许|要不|要求|还得|查看|增加|重新|"
    r"\b(?:how|why|where|what|when|which|whether|could i|would you|can you|give me|need|"
    r"wish|will|might|possibly|provided|assuming|else|once|unless|then|should|must|please|"
    r"i want|my order|may i|tell|book|again|add|extra|more|send|renew|another|and|order|"
    r"new|too many|beside|as well|instead|one more|want|let|call|wait|first of all)\b"
)
# None of these constructs can excuse a host veto.
EN_BEGIN = re.compile(
    r"^(?:the|my|every|all|both|a|an|it|it's|i|this|there|there's|one|half|no|nothing|"
    r"none|after|under|even|during|each|within|by|on|when|neither|since|its|just|at|"
    r"only|our|everywhere|as|not|inside)\b"
)
ZH_FAULT = re.compile(
    r"不|没|都|了|就|还是|一直|太|裂|烂|坏|掉|脏|缺|错|问题|断|漏|湿|污|卡|破|"
    r"失|黑|偏|塌|短|褪|空|慢|歪|少|糊|散|松|化|味|差|全|发|还在|明显|只有|完全|又|根本|照样"
)
EN_FAULT = re.compile(
    r"\b(?:is|was|were|are|seems?|turned|left|too|came|did|not|had|has|won't|can't|"
    r"cannot|doesn't|didn't|wouldn't|couldn't|aren't|don't|could|arrived|turned|broke|"
    r"looks?|feel|keeps?|gets?|never|only|no|nothing|off|out|wrong|fell|[a-z]{3,}ed)\b"
)
PERSON = re.compile(r"\b(?:he|she|it|they|we|i|you)\b|我[想需来要]|您|你")
UNBOUND = re.compile(
    r"\b(?:has|had|was|are|were|is|can|the|a|an|need|go|going|my|this|to|had|of|please)\s*$"
)


def complete(s):
    # Match the entire line including mixed-language requests.
    s = s.casefold().replace("’", "'")
    s = re.sub(r"在\[item\]上|订\[item\]|\[item\]|\b(?:send me a refund|asking for|so)\b", " ", s)
    remaining = ZH_PAY.sub(" ", s)
    return all(w in PAY for w in WORDS.findall(remaining))


def split(text):
    """Greedily remove only a recognizable refund suffix. No search in the middle."""
    words = PART.findall(text)
    end = len(words)
    while end and words[end - 1] in {"了", "嘛", "呀", "啊", "吧", "吗", "呢"}:
        end -= 1
    if not end:
        return text
    while end:
        w = words[end - 1]
        if w.isascii() and w in PAY:
            end -= 1
        elif not w.isascii():
            for count in range(min(end, 4), 0, -1):
                if ZH_PAY.fullmatch("".join(words[end - count : end])):
                    end -= count
                    break
            else:
                break
        else:
            break
    if not ASK.search(" ".join(words[end:])) and not re.search(
        r"退|拿回|钱还我|还我钱", "".join(words[end:])
    ):
        return text
    return (
        "".join((" " + w + " " if w.isascii() else w) for w in words[:end])
        .replace("  ", " ")
        .strip()
    )


def marks(s, table):
    """Longest informative term in Chinese, one word in English."""
    toks = WORDS.findall(s)
    i = 0
    while i < len(toks):
        word = toks[i]
        value = table.get(word, 0)
        if not word.isascii():
            for n in range(2, min(5, len(toks) - i + 1)):
                part = "".join(toks[i : i + n])
                z = table.get(part, 0)
                if z and z > 0.6 * value:
                    word = part
                    value = z
        yield word, LABELS[value % 10] if value else "unknown", value // 10
        i += 1 if word.isascii() else len(word)


def evidence(lead, item, table):
    s, hits = tag(lead, item)
    if covered(lead, item) or (hits == 1 and ASK.search(s) and complete(s)):
        return dict(channel="covered", hold=None)
    s = s.casefold().replace("’", "'")
    prefix = split(s)
    matched = hits == 1
    eligible = bool(prefix and prefix != s)
    if matched:
        start = re.match(
            r"^(?:我(?:的)?|我的这款|我买的|我订的|我付了|付了|买了|the|my|this|a)?\s*\[item\]",
            prefix,
        )
        if not start:
            return dict(channel="free", hold="unresolved_item")
        prefix = prefix[start.end() :].strip()
    if not eligible or not prefix:
        return dict(channel="free", hold="unexplained_text")
    zh = bool(re.search("[一-鿿]", prefix))
    if NOISE.search(prefix) or ASK.search(prefix) or (zh and re.search("[a-z]", prefix)):
        return dict(channel="free", hold="another_clause")
    roles = list(marks(prefix, table))
    if not roles or (not matched and not zh and not EN_BEGIN.search(prefix)):
        return dict(channel="free", hold="unclear_subject")
    # A strong action word outside the refund clause is suspect, except where a
    # negation makes it a failure description ("won't start").
    risks = []
    damage = []
    for i, (_word, role, gap) in enumerate(roles):
        if role == "action" and gap >= (21 if zh else 18):
            previous = roles[i - 1][0] if i else ""
            modifier = zh and i + 1 < len(roles) and roles[i + 1][0] in ("的", "时", "后的", "上的")
            if not modifier and previous not in (
                "根本",
                "没",
                "不",
                "没有",
                "can't",
                "not",
                "couldn't",
                "won't",
                "doesn't",
                "wouldn't",
                "didn't",
                "the",
                "in",
                "at",
                "of",
                "by",
                "on",
                "my",
                "every",
            ):
                risks.append(i)
        if role == "fault" and gap >= 12:
            damage.append(i)
    channel = "named" if matched else ("chinese" if zh else "english")
    if risks:
        return dict(channel=channel, hold="possible_action")
    if not damage and not (ZH_FAULT if zh else EN_FAULT).search(prefix):
        return dict(channel=channel, hold="unclear_issue")
    if not zh:
        predicates = damage + [i for i, (_, k, _) in enumerate(roles) if k == "action"]
        if UNBOUND.search(prefix) or (
            len(roles) > 1
            and roles[-1][1] in ("unknown", "other")
            and predicates
            and not any(
                t[1] == "glue" or t[0] in {"down", "out", "off"}
                for t in roles[max(predicates) + 1 : -1]
            )
        ):
            return dict(channel=channel, hold="trailing_fragment")
        if PERSON.search(prefix, 1) and not re.search(r"\b(?:when|while|as|then|that) i\b", prefix):
            return dict(channel=channel, hold="another_subject")
    if zh and (
        any(
            k == "other" and level >= 43 and (len(w) > 1 or idx == 0 or idx == len(roles) - 1)
            for idx, (w, k, level) in enumerate(roles)
        )
        or re.search(r"(?<![成少掉缺多出大长短])了.{3,}$", prefix)
    ):
        return dict(channel=channel, hold="unresolved_subject")
    return dict(channel=channel, hold=None)
