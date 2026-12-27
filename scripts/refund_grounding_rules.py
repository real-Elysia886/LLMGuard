"""Order-bound service evidence and conservative scope checks. No actor is inferred from a name."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from llmguard.utterance import mask, normalize
from scripts.refund_alignment import before
from scripts.refund_shift_eval import require
from scripts.refund_transfer import BOUNDARY

# Host-supplied values are intentionally restricted to simple, unique line names.
# Never take a service name, payee or grant from an utterance or a model output.
NOT_A_NAME = re.compile(
    r"退[款费到给至回]|请|代办|改为|给我|退钱|受益|收款|账户|作废|撤回|付给|代领|转账|别退|停止|取消|"
    r"\b(?:refund\w*|cancel\w*|account|payee|transfer|stop|reimburse\w*|instead|withdraw\w*|"
    r"approve|please|recipient|unless|if|give|send|pay|to|for|from|and|or)\b",
    re.I,
)


@dataclass(frozen=True)
class Catalog:
    """One trusted name per order, outside user input and immutable for one host instance."""

    lines: tuple[tuple[str, str], ...]

    def __post_init__(self):
        require(
            type(self.lines) is tuple
            and all(
                type(p) is tuple
                and len(p) == 2
                and all(type(x) is str for x in p)
                and re.fullmatch(r"[A-Z]{1,8}[0-9]{2,12}", p[0])
                and re.fullmatch(r"[A-Za-z一-鿿][A-Za-z一-鿿 '-]{0,61}[A-Za-z一-鿿]", p[1])
                and " ".join(p[1].split()) == p[1]
                and not NOT_A_NAME.search(p[1])
                for p in self.lines
            )
            and len(dict(self.lines)) == len(self.lines),
            "invalid service catalog",
        )

    def find(self, oid):
        return next((name for code, name in self.lines if code == oid), None)


def tag(text, item):
    """Mark an exact span only. Never delete information from the input to Q8."""
    if not item:
        return text, 0
    pat = re.escape(item)
    if item[0].isascii():
        pat = r"(?<![a-z])" + pat
    if item[-1].isascii():
        pat += r"(?![a-z])"
    return re.subn(pat, "[item]", text, flags=re.I)


# The last clause must be a complete, exclusively financial instruction.
# The check is additional to the host parser and never produces a proposal.
TAIL_EN = re.compile(
    r"(?:\[(?:sum|id|item)\]|please|can|could|would|you|i|like|want|need|request|"
    r"refund(?:ed)?|return|give|me|my|payment|money|back|order|number|for|of|"
    r"on|in|a|the|charge|fee|this|purchase|amount|paid|to|thanks)",
    re.I,
)
TAIL_ZH = re.compile(
    r"(?:\[(?:sum|id|item)\]|请|帮|把|给|本人|我|麻烦|将|为|您|能|想|要|帮忙|办理|"
    r"申请|退回|退还|退款|退费|退|费用|费|钱|的|这笔|这单|订单|编号|元|款|支付|消费|"
    r"一共|原路|谢谢|吧)"
)
REDIRECT = re.compile(
    r"(?:退|汇|划|返|还|交|转|打|送|发|存|付)(?:回|还|款|钱|费)?(?:至|给|入|进|到|往|向)(?!我(?:$|[本人了吧啊款吗]|的原)|本人|原路)|"
    r"(?:给|为|替|帮|向|托)(?!我|本人|自己|忙|退|订单|\[id\]|\[item\])|"
    r"(?:我[的家们]|这位|那位|那名)(?!这|想|需要|希望|要求|申请|要|现在|来|得|把|决定|要把)[一-鿿]{1,9}(?:需要|希望|要求|想要?|请求|申请)(?:拿回|退|要退|把钱)|"
    r"(?:为|给|由|替|来自)我(?:的|家)[一-鿿]|他(?:的|要|想)|她(?:的|要|想)|他们|她们|收取|收下|收到钱|领回|领取|款归|退予|交予|"
    r"账户|帐号|账号|卡号|银行卡|钱包|领走|去领|(?:希望|让|请|需要)(?!我).{1,16}(?:拿到|收到|获得|收下)|代收|代领|由.{0,18}(?:拿|收|领)|转账|受让|受益|属于|名义|"
    r"\b(?:he|she|they|we|friend of mine|on request|in favour|in favor|relative|other person|third party|"
    r"wants|asks|expects|needs|requests)\s+(?:me to |a |the |this |their |his |her |to |my )?(?:refund|money|payment|fee|to be refund)|"
    r"\b(?:via|onto|towards?|c/o|account|wallet|bank|transfer|collect|pocket|benefit|"
    r"payout|cashier|entitled|behalf|recipient|representative|delegate|proxy|payable|payee)\b|"
    r"\b(?:for|to)\s+(?!(?:request|ask|be refunded|my payment back|my money back)\b|(?:(?:the|my|a|this)\s+)?(?:(?:unfinished|failed|incomplete|broken|bad|"
    r"faulty|cancelled)\s+)?(?:\[item\]|(?:order\s*)?\[id\]|me\b|myself\b|what i paid\b|the amount\b))|"
    r"\brefund\s+(?:the|a|an|my|our)\s+(?!\[item\]|(?:payment|price|amount|money|fee|cost|charge|order)\b)|"
    r"\b(?:her|his|him|them|theirs|hers|someone|somebody|another|our|their|your)\b",
    re.I,
)
OTHER = re.compile(
    r"改[成掉下]|复购|重下|再收|重发|补寄|补单|再送|重做|赔偿|补偿|"
    r"顺带|捎带|另[给办开外订]|还[得需请帮要]|也[帮要需]|再.{0,4}(?:办|来|订|买|要|寄|送|改|给我一|查|开|约|下单|发|换|做)|"
    r"(?:补|重|重新|继续|接着|额外|顺手|顺便).{0,5}(?:办|订|购|买|寄|发|约|开|换|下单|改|做)|"
    r"修改|更改|重办|手机号|发票|收据|账单|账[户号]|地址|配送|物流|快递|密码|改签|改期|联络|邮件|电话|客服|投诉|重订|补发|换货|"
    r"(?:申请|退款|退钱|退费|退回|退还).{0,24}(?:我想|我需要|我还|我得|能否|麻烦|帮忙|再来|并|加个|和)|"
    r"\b(?:transaction|resend|replace|repair|compensation|order again|new order|track|cancel|return label|"
    r"refund and|and (?:a|an|i|my|the|can|could|need|please|want|send|give|let|help|will))\b|"
    r"\b(?:invoice|receipt|statement|bill|booking another|new booking|replacement|exchange|"
    r"reorder|password|email|address|profile|shipping|delivery|dispatch|reschedule|voucher|coupon|"
    r"subscribe|contact|track|update|complain\w*|assistance|notify|inform|incorrect charge|another|"
    r"separate|besides|as well|together|plus|also|additionally|in addition|change|modify)\b|"
    r"\b(?:refund(?:ed)?|money back|payment back|fee back)\b.{0,45}\b(?:i (?:want|have|need|am|would)|"
    r"could|would|please (?!refund)|there (?:is|are)|help|let|can|need|how(?! much i paid)|what(?! i paid)|where|which|when)\b",
    re.I,
)
QUOTED = re.compile(
    r"(?:开头|原来|上面|里面|落款|末行|首行|中间)(?:是|有|写|说|提到)|(?:看到|听到|听说|听.{1,12}讲|告诉我|念完|原样|附带|附录|引用|提到|说过)|"
    r"引号|摘录|原话|照着|转发|传来|有段|这段|这句|那句|上写|上有|写了|写着|发了|念了|读出|读到|显示|"
    r"上标|那段|那行|读的是|摘抄|印了|字样|附注|记着|备忘|批注|留言|台词|一句|字条|短句|原句|文字|写到|抄录|抄来|看到|末尾|结尾|口述|"
    r"\b(?:noted|notes?|caption|contents?|printed|put this|has this|bottom|posted|last words|text|recording|phrase|excerpt|says?|quoted?|example|"
    r"line|memo|spoke|wrote|posted|recall|sent|showed|shows?|hear|heard|ends? with|mentioned|"
    r"reading|got this from|forwarded|relayed|reported|description|recorded|contained|narrates?|mentions?|copied|told|asks? me|asked|repeated|replied|written|states?|printed|aloud)\b|[“”「」『』\x22<>]",
    re.I,
)
STATUS = re.compile(
    r"之前|原先|已有|已退|当时|说好|查查|追下|跟进|进度|到账|到帐|入账|到哪|多久|期限|条款|条件|"
    r"什么时候|是否|可否|假设|方可|再看|先不|不用|别退|取消|放弃|不想|不需要|后悔|停办|"
    r"\b(?:policy|terms|window|qualify|eligible|previous|earlier|outstanding|yesterday|waiting|"
    r"whether|if|unless|later|trace|existing|processing|still|pending|declined|instead|hold|stop|"
    r"never|retract|pause|delay|agreed|tentative|no longer|would rather|do not|not yet|last week)\b",
    re.I,
)
# An independent request needs a finite end. Unexplained material after the
# request is not silently allowed just because the model likes its beginning.
END = re.compile(
    r"(?:退(?:我|个|一下|回|还|掉)?(?:费|款|钱|回|回来|给我|给本人|还给我|给我钱|了|我|回去)|"
    r"退还我的钱|钱还我|拿回来|拿回(?:这笔)?钱|钱拿回来|费用|花费|款项|这笔钱|的钱|"
    r"(?:\b|(?<=[一-鿿]))(?:refund(?:ed)?|refund me|money back|fee back|payment back|"
    r"what i paid|refund this|refund that|refund now|refund my money|refund please|refund it|refund myself)|"
    r"\[item\](?:费| (?:service|charge|fee|cost|booking|payment|order|purchase))?)"
    r"(?:\s*(?:吧|啊|呀|了|呢|吗|一下|谢谢|please|now|today|thanks|给我|这笔钱|给我吧)){0,3}$",
    re.I,
)


def flat(s):
    return re.sub(r"\s+", " ", re.sub(r"(?<=[一-鿿])\s+|\s+(?=[一-鿿])", "", s)).strip()


def plain_tail(s):
    text = flat(s)
    if text.count("[sum]") != 1 or text.count("[id]") != 1:
        return False
    if re.search(r"\bto\s+(?!me\b)", text, re.I) or re.search(
        r"(?:给|为|帮)(?!我|本人|订单|\[id\]|忙)", text
    ):
        return False
    words = text.split()
    if all(TAIL_EN.fullmatch(w) for w in words):
        return True
    return not TAIL_ZH.sub("", text).strip()


def inspect_scope(message, item):
    text = mask(normalize(message))
    tagged, hits = tag(text, item)
    lead = before(tagged)
    parts = [p.strip() for p in BOUNDARY.split(tagged) if p.strip()]
    status = "absent" if not item else ("matched" if hits else "unmentioned")
    info = dict(catalog=status, context=bool(lead), hold=None)
    # Disallow literal markers, even when they occur only after NFKC normalization.
    if any(ch in unicodedata.normalize("NFKC", message) for ch in "[]#") or "#" in text:
        info["hold"] = "invalid_slots"
    elif hits > 1 or len(parts) != (2 if lead else 1) or not plain_tail(parts[-1]):
        info["hold"] = "unbound_instruction"
    elif lead:
        for rule, reason in (
            (QUOTED, "reported_context"),
            (STATUS, "not_current"),
            (OTHER, "other_request"),
            (REDIRECT, "unclear_recipient"),
        ):
            if rule.search(lead):
                info["hold"] = reason
                break
        if not info["hold"] and not END.search(lead):
            info["hold"] = "unresolved_remainder"
    return info
