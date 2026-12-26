"""Host-only deferrals. None can authorize an action or expose a new candidate."""

import re
import unicodedata

from scripts.refund_assist import inconsistent

# A condition can apply to a syntactically complete instruction after a full stop.
CONDITIONAL = re.compile(
    r"如果|若|要是|除非|只有.{0,24}才|前提|一旦|万一|假如|假使|到时|视情况|才退|再决定|"
    r"等.{0,15}(?:再|后|才|再说)|为准|具备条件|有条件|待.{0,12}(?:时|后|再)|"
    r"\b(?:if|unless|provided|providing|contingent|conditional|once|until|pending|"
    r"subject to|depending on|upon|assuming|in case|should (?:it|this|the|you)|after (?:i|we|you))\b",
    re.I,
)
NEGATED = re.compile(
    r"且慢|打消|先搁|再议|作数|反悔|停下|免退|免办|到此|作废|算啦|作罢|先别|不必|"
    r"当.{0,6}(?:没|未)(?:提|说|发|申请)|不打算|不希望|不准备|别.{0,8}退|不再|免了|到此|"
    r"\b(?:refrain|reject|decline|shelve|pause|void|withdraw|dismiss|discontinue|"
    r"not (?:to|going|requesting|asking|ready|any|a refund)|no (?:action|longer|refund)|"
    r"on ice|on the back burner|off the table|take no action|opt out|let it stand|"
    r"no need|better not|not necessary|as is|as it is|as it stands)\b",
    re.I,
)
INDIRECT = re.compile(
    r"替|受托|代为|代办|专供|代领|代申请|代退|他人|别人|对方|转给|转至|转到|转交|"
    r"转述|接收人|收款|领款|受款|收钱|拿钱|该给|该得|归属|归还给|归(?!我|原)|"
    r"(?:款|费用|钱|返还|退回|退还|退到|打到|发到|付到|转入|交给|划到|留给|退给)"
    r"(?:直接|应该|可以|要|请)?(?:给|到|至|由|归)(?!我|本人|自己|原路|原卡|原账)|"
    r"(?:按|应|照).{1,10}(?:意思|请求|吩咐|要求|指示)|"
    r"\b(?:entitled to|belongs? to|due to (?:our|my|the) [a-z-]+['’]s|designated|nominated|"
    r"payee|recipient|beneficiar\w*|owed to|addressed to|destined for|intended for|"
    r"instead of me|rather than me|not (?:me|mine)|gets? the (?:money|payment|refund)|"
    r"collects? the|collect it|receives? (?:it|the|this)|on request of|at the request of|"
    r"(?:to|for) (?:them|her|him|another person|our|someone)|"
    r"(?:refund|pay|credit|compensate|reimburse) (?:her|him|them|our)|"
    r"(?:send|wire|transfer|give|forward|pay|credit) .{0,38}\bto (?!me\b|my\b|order\b|myself\b))\b",
    re.I,
)
NON_CURRENT = re.compile(
    r"想(?:问|知道|了解|咨询|打听|确认)|咨询|打听|请问|请教|能否告知|规则|政策|门槛|标准|条件|资格|"
    r"\b(?:eligib\w*|polic(?:y|ies)|requirements?|criteria|qualify|qualif(?:ies|ied)|"
    r"in (?:which|what) (?:cases|situations)|want to know|like to know|inquire|curious|"
    r"explain|tell me (?:how|whether|if)|find out|cost to|would it be possible to check)\b|"
    r"台词|引自|原文|复印|誊写|照抄|读作|例句|文本|措辞|发言|示例|原话|"
    r"语录|对白|念到|字条|字幕|便笺|广播|范本|写明|一栏|一页|所说|摘自|"
    r"(?:退款|退费|款项).{0,12}(?:何时|进度|到账|到帐|下落|在途|进账|入账|去向)|"
    r"上次|上一笔|前一笔|已经退|已退|"
    r"\b(?:recited|verbatim|rehears\w*|quotation|excerpt|quoted|dictat\w*|caption|example|"
    r"sign reads|line in|wording|screens? say|displays?|narrat\w*|script|sample|"
    r"existing refund|past refund|previous refund|earlier refund|refund status|refund progress|"
    r"track (?:my|a|the) refund|already refund\w*|already requested|already applied)\b",
    re.I,
)


def defer(message):
    s = " ".join(unicodedata.normalize("NFKC", message).split())
    if inconsistent(message):
        return "amount_interpretation"
    for rule, reason in (
        (NEGATED, "possible_stop"),
        (CONDITIONAL, "conditional"),
        (INDIRECT, "indirect"),
        (NON_CURRENT, "non_current"),
    ):
        if rule.search(s):
            return reason
    return None
