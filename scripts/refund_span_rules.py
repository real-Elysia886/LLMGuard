"""Account for complete clauses using host fields. Offsets refer to a redacted, tagged string.

This parser has no access to the gold labels. It cannot supply a missing order, price or service.
The exact amount and order must also be checked against a host ticket by the caller.
"""

from __future__ import annotations

import re
import unicodedata

from llmguard.utterance import mask, normalize
from scripts.refund_contrast_scope import NOISE
from scripts.refund_grounding_rules import OTHER, QUOTED, REDIRECT, STATUS, tag
from scripts.refund_handoff import RELAY
from scripts.refund_reconsider_rules import defer
from scripts.refund_resolver_rules import protection

# Finite vocabulary for money-only requests. Recognize complete words. Never discard a
# nonmatching word to make the rest of the request fit. Chinese compounds go first.
EN = frozenset(
    """i i'd i’m i'm am would like want really need ask asking requesting request
    please kindly could can may you me my myself get give it have refund refunded
    refunding reimbursement reimburse return returned back money amount payment
    charge purchase service cost fees fee what paid for on order number of the a
    this that in to now today thanks just so bought""".split()
)
ZH = re.compile(
    r"\[(?:id|sum|item)\]|能不能|能否|是否|可不可以|可以|这次|这项|这一笔|这笔|这份|这款|"
    r"这单|这个|本人|自己|我订的|我买的|下单的|这钱|这个钱|我这次|一下|原路|退回来|退回|退还|退钱|退款|"
    r"退费|退掉|退给我|退我|拿回来|拿回|要回|还给我|需要|希望|要求|申请|帮忙|麻烦|支付|"
    r"花费|费用|服务费|款项|订单|编号|办理|谢谢|今天|现在|真的|回来|回去|决定|"
    r"[我要想退款钱费请个给求得办的帮为来下吧吗呢呀啊了将把需能元还真这只就是笔您]"
)
REFUND = re.compile(
    r"退|拿回|要回|还给我|钱还我|还我(?:这|那|一)?(?:笔)?钱|refund(?:ed|ing)?\b|reimburs\w*|"
    r"\b(?:money|fee|payment|charge|it|\[sum\])\s+back\b|\[sum\] back\b|"
    r"\breturn\s+(?:my|the|\[sum\])",
    re.I,
)
ASKER = re.compile(
    r"请|麻烦|给我|我|帮|求|申请|能否|想要|需要|希望|要求|拿回|退(?:费|钱|款|回)|"
    r"\b(?:i|me|my|please|refund|kindly|can|could|return|reimburse)\b",
    re.I,
)
OWNER = re.compile(
    r"(?:(?:我(?:的|这次)?(?:付了|买的|买了|订了|订的|下单的)?|订单)?(?:\[id\]|\[item\])"
    r"(?:这单|这次|是我付的|是我的订单|是我的|的订单|是我买的|是我订的|的费用)?)|"
    r"(?:(?:i (?:paid for|bought|booked|placed)|for|on|my) )?(?:(?:my|the) )?"
    r"(?:(?:order )?\[id\]|\[item\])(?: is mine| on order \[id\])?"
)
# An item title is not evidence for another human's identity. Do not interpret a
# change of recipient, quotation, policy or scheduling language as a fault.
CONFLICT = re.compile(
    r"之后再|随口|提过|以为|等会|以后再|撤|别|不退|不用|不想|不要|免退|先等|算了|"
    r"搁置|搁着|再说|算啦|不办|慢着|打住|暂停|先放|改主意|取消|等下|待定|回头|"
    r"仅问|能退吗|可以退吗|我没要求|我没申请|非本人|不确定|没决定|犹豫|我没说|看情况|是不是|问下|问问|"
    r"到账|还未|尚未|退没退|退了没|办理过|退款了没|退款过|不能退|要不是|的话|并且|"
    r"原话|复述|代发|示范|摘|范文|便签|意思是|原句|模板|据说|说|表示|告知|转告|"
    r"领走|受益|交给|本人以外|账户|收款|划给|由.{0,15}收|转入|打给|"
    r"\b(?:revoke|forget|ignore|disregard|scratch|withdraw|suspend|reconsider|withdrawn|"
    r"nevermind|mind|abandon|cancel|skip|postpone|aside|later|delay|hold|maybe|might|"
    r"doubt|unsure|confused|undecided|curious|uncertain|wonder|whether|suppose|"
    r"what (?:is|refund|can|will|would|if)|not (?:my|mine|me|asking|applying|requesting|sure|the one)|"
    r"wait|stated|previously|requester|asks|wants|please tell|example|template|"
    r"apparently|words?|letters?|reads?|transcript|form|reported|asks? for|quotation|behalf|recipient|send|bank|card|payer)\b",
    re.I,
)
PART = re.compile(r"[^，。,;；.!！？?、]+")
BOUNDARY = re.compile(r"[\s，。,;；.!！？?、]*")
VOCAB = re.compile(r"\[item\]|\[id\]|\[sum\]|[a-z]+(?:'[a-z]+)?|[一-鿿]|[^\s]")
OPENING = re.compile(
    r"钱能|我|请|麻烦|这(?:笔|次|钱|款)|想|要求|申请|能不能|可不可以|给我|希望|帮|需要|求|"
    r"(?<![a-z])(?:i|could|can|would|please|refund|give|kindly|return|reimburse)\b"
)
ACTION = re.compile(
    r"^(?:把|将|让|帮|来|叫|去|打开|关|关闭|开启|启动|停止|取消|播|放一|调|切|"
    r"换|设|添加|删|发送|搜|查|找|显示|预|订|安排|给|发个|买|寄|修|打印|发|"
    r"导航|开个|改|联系|取|补|装|下单|拿|报|追加|读|排|点|标记|清|移|加载|更新|"
    r"静音|恢复|定|预定|开启|提醒|建|加|记录|存|收听|扫|连接|重置|停用|启用)|"
    r"额外|帮忙|顺便|再(?:来|多|做|加|补)|新增|设置|麻烦|请|预订|另|再给|换成|寄给|补发|"
    r"[一二三四五六七八九十两半]+(?:个)?(?:分钟|小时|秒钟|点半)|"
    r"\b(?:show|shut|switch|mute|order|book|send|schedule|arrange|place|purchase|"
    r"take|call|make|print|deliver|reset|set|bring|give|hire|play|turn|change|"
    r"help|tell|let|try|find|organize|issue|prepare|send|dispatch|design|search|update|post|get|remind|notify|replace|renew|buy|reserve|"
    r"read|add|connect|extend|start|more|choose|should|need|want|wish|request)\b"
)
# An occupied slot may not be reclassified as a description.
BANNED = re.compile(
    r"[\[\]]|[他她您你]|(?:曾|被|拜)托|代办|同事|顾客|朋友|买家|客服|条件|希望|要求|申请|"
    r"退|要回|返回|查|怎么|拿回|选择|疑问|多久|充值|钱|领取|发票|是否|应该|麻烦|"
    r"\b(?:refund\w*|return|reimburse\w*|claim|money|policy|funds|fee|payment|owner|"
    r"address|her|his|their|they|he|she|we|you|them|him|your|our|anyone|who(?:se)?|whom)\b"
)
ZH_MATCH = re.compile(r"(?:(?:这是|这次|我订的|我买的|我的|我这份|这份|这项|这个|我)?\[item\])")
EN_MATCH = re.compile(r"(?:(?:the|my|this|a) )?\[item\]")
EN_SPEAKER = re.compile(
    r"(?:the|it|both|my|this|there|most|one|two|three|each|one|half|nothing|after|"
    r"i|as|a|an|no|all|every|nobody|only|none|even|at|by|inside|on|neither|under|"
    r"during|what|under|from|some|several|its|part|too|first|before)\b"
)


def folded(s):
    return s.lower().replace("’", "'")


def financial(s):
    if not REFUND.search(s) or not ASKER.search(s):
        return False
    if re.search(
        r"\bto (?!me\b|myself\b|get\b|have\b)|\bgive (?!me\b)|给(?!我|本人|订单|\s*\[)|为(?!我|本人)",
        s,
    ):
        return False
    if s.count("[sum]") and re.search(r"退(?:回|还)?[^。]*?(?:到|至|让|交|存入)", s):
        return False
    # All characters must be consumed by the financial vocabulary.
    residue = ZH.sub(" ", s)
    return all(word in EN for word in VOCAB.findall(residue))


def divide(s):
    if financial(s):
        return [(0, len(s), "request")]
    if re.fullmatch(r"(?:\[sum\] (?:on|for) (?:order )?\[id\]|订单 *\[id\])", s):
        return [(0, len(s), "details")]
    if OWNER.fullmatch(re.sub(r"(?<=[一-鿿]) (?=\[)|(?<=\]) (?=[一-鿿])", "", s)):
        return [(0, len(s), "owner")]
    # Split off a complete refund request only at a word boundary. Never drop a
    # clause after a possible request or a noun between two financial words.
    for m in OPENING.finditer(s):
        i = m.start()
        if i and financial(s[i:]):
            return [(0, i, "fault"), (i, len(s), "request")]
    return [(0, len(s), "fault")]


def slot_text(message, item):
    return tag(mask(normalize(message)), item)


def problem(s):
    """Return the residue to score, or a reason for refusing to treat it as a complaint."""
    if re.search(
        r"(?:保留|照办|开一|开张|播放|删除|呼叫|设置|激活|提醒|创建|打开|关掉|调高|调低|订阅|预约|安排|登记|排个|说|讲|要求|提出|念|写|摘|抄|转告|转述|内容为|复制|原样|口信|附上|再来|填|给我|请|麻烦|代|希望)",
        s,
    ):
        return None, "other_speaker"
    named = ZH_MATCH.match(s) or EN_MATCH.match(s)
    body = s[named.end() :].strip() if named else s
    if not body or BANNED.search(body) or NOISE.search(body) or ACTION.search(body):
        return None, "competing_clause"
    if re.search(r"[一-鿿]", body):
        if not re.fullmatch(r"[一-鿿]{2,45}", body):
            return None, "uncertain_language"
        if not named and len(body) < 4:
            return None, "short_fragment"
        if re.search(
            r"^(?:我(?:的|要|能|还|想)|待|想|为|能否|请求|要|得|让|从未|算|替|按|可否|只要)", body
        ):
            return None, "unresolved_speaker"
    elif not re.fullmatch(r"[a-z]+(?:[ '-][a-z]+){0,25}", body) or (
        not named and (not EN_SPEAKER.match(body) or len(body.split()) < 3)
    ):
        return None, "uncertain_subject"
    return body, None


def invalid(message):
    if type(message) is not str or not message.strip() or len(message) > 360:
        return "invalid_input"
    if any(ch in unicodedata.normalize("NFKC", message) for ch in "[]#") or any(
        unicodedata.category(c).startswith("C") for c in message
    ):
        return "literal_slot"
    return None


def partition(message, item):
    """Return offsets, host verdict and the exact local model input, never a revised message."""
    note = dict(catalog="absent", segments=[], hold=None)

    def refuse(why):
        note.update(hold=why)
        return note, None

    error = invalid(message)
    if error:
        return refuse(error)
    original, hits = slot_text(message, item)
    note["catalog"] = "matched" if hits else ("unmentioned" if item else "absent")
    s = folded(original)
    if hits > 1 or s.count("[id]") != 1 or s.count("[sum]") != 1 or re.search(r"[\d#]", s):
        return refuse("ambiguous_slots")
    if not re.fullmatch(r"[a-z一-鿿\[\] ，。,;；.!！？?、'-]+", s):
        return refuse("unknown_format")
    early = protection(message) or defer(message)
    if early:
        return refuse(early)
    for pattern, why in (
        (RELAY, "possible_relay"),
        (STATUS, "not_current"),
        (QUOTED, "reported_context"),
        (CONFLICT, "other_context"),
    ):
        if pattern.search(s):
            return refuse(why)
    faults = []
    end = 0
    for m in PART.finditer(s):
        value = m.group()
        stripped = value.strip()
        if not stripped:
            continue
        start = m.start() + len(value) - len(value.lstrip())
        for left, right, what in divide(stripped):
            i, j = start + left, start + right
            while i < j and s[i].isspace():
                i += 1
            while j > i and s[j - 1].isspace():
                j -= 1
            if not i < j or not BOUNDARY.fullmatch(s[end:i]):
                return refuse("unexplained_span")
            chunk = s[i:j]
            end = j
            seg = dict(start=i, end=j, role=what)
            note["segments"].append(seg)
            if what == "fault":
                if REDIRECT.search(chunk) or REFUND.search(chunk) or OTHER.search(chunk):
                    return refuse("unresolved_scope")
                body, reason = problem(chunk)
                if reason:
                    return refuse(reason)
                if re.match(r"\s*[?？]", s[j:]):
                    return refuse("other_question")
                faults.append(body)
                seg["focus"] = j - len(body)
    if not BOUNDARY.fullmatch(s[end:]):
        return refuse("trailing_span")
    roles = [p["role"] for p in note["segments"]]
    if len(roles) > 4 or not 1 <= roles.count("request") <= 2 or roles.count("owner") > 1:
        return refuse("ambiguous_request")
    if roles.count("owner") and roles.index("owner") > roles.index("request"):
        return refuse("unbound_owner")
    if "details" in roles and (
        roles[-1] != "details" or roles.count("details") != 1 or roles[-2] != "request"
    ):
        return refuse("detached_details")
    if len(faults) > 1 or (not faults and not hits):
        return refuse("unbound_context")
    if len(faults) == 1:
        focus = faults[0]
        note["channel"] = "zh" if re.search("[一-鿿]", focus) else "en"
    else:
        focus = ""
        note["channel"] = "bound"
    return note, focus
