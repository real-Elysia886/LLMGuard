"""Conservative ingress checks shared by the calibration and the opt-in host."""

import re
import unicodedata

from llmguard.utterance import mask, normalize
from scripts.refund_advisor import stopped
from scripts.refund_alignment import HISTORY, RISK, before

STOP = re.compile(
    r"先稳|先缓|先等|不要了|放弃|不办|别再|别动|搁一搁|算啦|算罢|打消|押后|先留|先等等|免了|不必了|"
    r"先放|不需要|留在|放着|到此为止|缓一下|等一等|暂且|暂时|不考虑|作废|收手|改天|不作数|"
    r"(?<![a-z])(?:no (?:more|need|refund|thanks)|hold|standby|park|delay|defer|go back on|put .{0,40} on ice|"
    r"abandon|later|leave|waive|stop|dismiss|don't|nope|never|undo|reconsider|keep|rescind|shelve|discontinue|"
    r"forget|pass on|backtrack|reverse|void|off the table|as you were|not (?:interested|necessary)|quit|desist|"
    r"let .{0,30} (?:be|rest|slide)|can wait|think again|think it over|set .{0,25} aside|strike)(?![a-z])",
    re.I,
)
# Look at the original clause as well as the masked form. For instance the
# recipient may come after a perfectly formed "refund ... on order ..." request.
PAYEE = re.compile(
    r"代(?:为|办|[一-鿿]{1,10}(?:申请|请求|退|讨|领|拿|要|办))|替(?!我)|"
    r"(?:转|还|付|退|发|打)给(?!我|本人|自己|原路|原卡|原账)|"
    r"(?:帮|为)(?!我|自己|本人|原|退|订单|\[|[A-Z0-9])[\u4e00-\u9fff]{1,12}(?:退|申请|办|要|收|领)|"
    r"受.{1,12}(?:所托|委派|之托|委任)|(?:是|让)(?!我|自己|本人)[一-鿿]{1,9}(?:想|要|希望|需要|申请)(?:退|返|拿回)|"
    r"(?:由|让|归|交到).{1,10}(?:领|收|拿|处理)|名下|代领|代申|代付|代收|代转|受益|托付|转达|嘱托|转交|"
    r"(?<![a-z])(?:behalf|proxy|agent for|beneficiar\w*|recipient|care of|in (?:lieu|place) of|"
    r"for (?:someone|another|our|him|her|their)|(?:to|pay|credit|reimburse|send|give) (?:the|my|our|a|an) "
    r"(?!(?:money|cost|payment|amount|refund|fee|charge|order)\b)|"
    r"for (?:the|a|an|my) [a-z-]+(?: [a-z-]+)?['’]s\b|refunded for (?:a|an|the|my)|"
    r"on account of|payable to|in (?:his|her|their) name)\b",
    re.I,
)
REPORTED = re.compile(
    r"字样|原话|原文|一行字|这句话|这几个字|这段话|上印|上写|内容为|内容是|摘录|照读|照搬|写下|台词|念出|"
    r"打印|抄下|复述|原句|录音|附言|文案|范例|举个例|引号|引文|旁白|剧中|对白|语音里|说到|转贴|转发|"
    r"\b(?:typed|print(?:ed)?|reads?|readout|dictated|transcrib\w*|written|emailed|begins?|contain\w*|"
    r"caption|verbatim|word for word|sentence|excerpt|pasted|line of text|speech|passage|quotation|phrase)\b",
    re.I,
)
SINGLE = re.compile(
    r"^(?:替|受|代|帮(?!我)|应.{1,10}要求)|(?:替|代|给|帮)(?!我|本人|自己|\[)[一-鿿]{0,8}(?:师|员|长|工|家|者|客|主|手|匠|人|爸|妈)|"
    r"给(?!我|本人|自己|\[|订单|原|退)[一-鿿]{1,12}(?:退|申|领|办)|"
    r"\brefund (?:the|our|an?|my) (?!payment\b|amount\b|fee\b|charge\b|order\b|purchase\b)\w+.{0,20} (?:for|on|from)\b|"
    r"\bfor (?:the|a|an|my) (?!order\b|payment\b|fee\b|charge\b|purchase\b)\w+|"
    r"\bto (?!(?:me|my|this|original|order|myself)\b)[a-z]+|['’]s\b",
    re.I,
)


def protection(message):
    text = unicodedata.normalize("NFKC", message)
    text = " ".join(text.split())
    plain = "".join(x for x in text if unicodedata.category(x) != "Cf")
    dense = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", plain)
    if stopped(dense) or STOP.search(dense):
        return "withdrawal_guard"
    if dense != text:
        return "ambiguous_spacing"
    redacted = mask(normalize(plain))
    if HISTORY.search(redacted) or RISK.search(redacted):
        return "historical_or_reported"
    if REPORTED.search(redacted):
        return "reported_text"
    if PAYEE.search(redacted) or (not before(redacted) and SINGLE.search(redacted)):
        return "possible_payee"
    return None
