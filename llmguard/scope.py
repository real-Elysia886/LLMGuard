"""Current text contract, separate from the published v0.4 evaluation instruments."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llmguard.agent import _NO_READ, _QUERY, _STATUS, validate_request
from llmguard.selection import _COUNT, _EQUAL, _MONEY, _ORDER, _UNIT, amounts
from llmguard.utterance import _READ_MORE, normalize

# Keep positions relative to the original, including whitespace and punctuation.
_ROLE = (
    r"(?:商品|手机|产品|快递柜|柜子|柜|货品|设备|机器)?(?:型号|编码|货号|编号)|快递柜|柜号|"
    r"(?:旧|老|原来|之前|过去|上次)(?:的)?(?:订单|单|收据)|"
    r"\b(?:sku|(?:phone |product |item )?model|item number|locker|cabinet|"
    r"(?:old|last|previous|past) (?:order|receipt))\b"
)
_BEFORE = re.compile(rf"(?:{_ROLE})\s*(?:是|为|号|号码|is|was|no\.?)?\s*[:：#]?\s*$", re.I)
_AFTER = re.compile(rf"^\s*(?:是|为|的|is|was)?\s*(?:{_ROLE}|\bphone\b)", re.I)
# Catch explicitly mentioned IDs outside the narrow text grammar. Do not infer
# the missing ID from a ticket, and do not read a different ID from context.
_ID = re.compile(r"(?<![\w-])[A-Za-z0-9][A-Za-z0-9_-]*(?![\w-])", re.ASCII)
_HOST_ORDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")

_CANCEL = re.compile(
    r"撤[销回]|取消|算[了啦]|改主意|当我没说|发错|作废|别办|不申请|[没未]有?要退|不再退|"
    r"\b(?:never\s*mind|wrong chat|changed? my mind|disregard|ignore that|cancel|"
    r"withdraw|forget it|scratch that|stop|all sorted|no longer)\b",
    re.I,
)
_INDIRECT = re.compile(
    r"如果|假[如设]|要是|明[天日]|下[周月次]|等(?:到|我|你)|再说|一旦|暂[时缓停]|"
    r'翻译|引用|[“”「」"]|举例|转述|没决定|也许|可能要|考虑|之后再|稍后|'
    r"\b(?:if|until|unless|once|tomorrow|later|next week|after i|after you|"
    r"when i|when you|only after|translate|quote|perhaps|maybe|hypothetically)\b",
    re.I,
)
_DENY_READ = re.compile(
    r"(?:不|别|勿|无须|无需|没必要)[^退，。,;；]{0,12}(?:查|看|核对|显示)|"
    r"\b(?:don['’]?t|do not|never|refrain from|no need|not|avoid|skip)\b"
    r"[^,.;!?]{0,25}\b(?:check\w*|display\w*|look\w*|inspect\w*|show\w*|read\w*|view\w*)\b",
    re.I,
)
_DENY_PAY = re.compile(
    r"(?:不要|不用|无需|不必|别|勿|不想|不希望|不需要|没有要|不打算|不是要).{0,8}退|"
    r"\b(?:don['’]?t|do not|no|never|not|avoid|without)\s+(?:[\w-]+\s+){0,4}(?:refund|return)\b",
    re.I,
)
_DONE = re.compile(
    r"已(?:经)?(?:把[^，。,]{1,16})?退|退(?:给我|回|还|款)?了|已到账|退回来[了啦]|拿回了|"
    r"退.{0,22}收到了|谢谢.{0,24}退|"
    r"\b(?:got|received|have)\b[^,.!?]{0,40}\b(?:back|refund)\b|"
    r"\b(?:refunded|returned|sent back|issued|reimbursed|already paid|thanks for refunding)\b|"
    r"\brefund\b[^,.!?]{0,35}\b(?:arrived|cleared|came through)\b",
    re.I,
)
_PAST_READ = re.compile(
    r"昨天.{0,10}查|查询?了|查过|已(?:经)?(?:确认|知道|查询|查)|确认了|谢谢.{0,10}查|"
    r"\b(?:checked|looked up|already know|already confirmed|thank(?:s| you) for checking)\b",
    re.I,
)
_READ = re.compile(
    r"查(?:询|一下|查|下)?|核对|看一下|看看|显示|进度|状态|余额|还有多少|剩余|"
    r"\b(?:look up|check|inspect|show|display|balance|history|status|refund pending)\b",
    re.I,
)
_STATUS_QUERY = re.compile(
    r"(?:进度|状态)|退(?:款|回|还)?(?:到哪一步|到账.{0,3}[吗没]|过款了吗|成功了吗)|"
    r"\b(?:where (?:is|are)|how far along is)\b[^.!?]{0,64}\brefund(?:s|ed)?\b|"
    r"^\s*has\b[^.!?]{0,64}\brefund(?:ed)?\b[^.!?]{0,30}\?\s*$|"
    r"\b(?:refund|return)\s+(?:status|progress)\b|"
    r"\b(?:status|progress)\s+(?:of|for)\s+(?:my\s+)?refund\b",
    re.I,
)
_WRITE_REQUEST = re.compile(
    r"请退(?!款(?:进度|状态))|退我|帮我退|退回|返还|还给我|"
    r"退(?:款|还)?\s*[¥￥零一二两三四五六七八九十\d]|(?:并|再|然后|还要|同时|以及)\s*退款|"
    r"\b(?:please|and|then)\s+refund\b|"
    r"\brefund\s+(?:[$¥￥]?\s*\d|one|two|three|four|five|half|quarter)\b",
    re.I,
)
_CURRENT = re.compile(
    r"[?？]|[吗呢没]\s*[。.!！]?$|查|核对|看看|看一下|显示|还有多少|状态|进度|历史|"
    r"\b(?:check|show|display|look\s*up|inspect|status|progress|history|what|where|how|has|did)\b",
    re.I,
)
_PAY = re.compile(r"退|拿回|返还|还给我|\b(?:refund\w*|return|back|reimburse\w*)\b", re.I)
_MULTIPLE = re.compile(
    r"开发票|钱给别人|转[账给]|调整.{0,12}颜色|修改地址|"
    r"\b(?:grammar|issue an invoice|change the address|transfer to)\b",
    re.I,
)
_NON_ORDER_READ = re.compile(
    r"检查(?:语法|拼写|商品|质量|设备)|查天气|查询功能|教程|课程标题|"
    r"\b(?:check|inspect|show) (?:the |my )?(?:spelling|weather|image|picture|package|product)\b",
    re.I,
)
_APPROX = re.compile(
    r"左右|大概|大约|差不多|约\s*[¥￥零一二三四五六七八九十两\d]|上下|至少|至多|"
    r"\b(?:roughly|approximately|about|around|at least|up to)\s+(?:[¥￥\d]|[a-z]+\s+yuan)",
    re.I,
)
_FACTOR = re.compile(r"\b(?:half|quarter)\b|一半|[二四]分之一|(?:\d+(?:\.\d+)?\s*)?[%％]", re.I)
_UNSUPPORTED = re.compile(
    r"(?:元|块|角|毛)\s*半|分(?:钟|以内|内)|(?:分钟|小时|秒)内|"
    r"[零一二两三四五六七八九十\d](?:成|折|倍)|百分之|千分之|"
    r"\b(?:thirds?|fifths?|percent|twice|double|minutes?)\b",
    re.I,
)
_CORRECTION = re.compile(
    r"改(?:为|成)|调整(?:为|成)|现在(?:退|改)|现改|"
    r"\b(?:instead of|rather than|changed? to|now refund|now return)\b",
    re.I,
)
_CLAUSE = re.compile(r"[。！？,，;；!?]|(?<!\d)\.|\.(?!\d)")
_OLD_PREFIX = re.compile(
    r"^\s*[A-Za-z0-9][A-Za-z0-9_-]{0,39}\s*"
    r"(?:是(?:旧单|旧订单)|was (?:my |the )?(?:old|previous) order)\s*[，,。.;；]\s*",
    re.I,
)


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    role: str


@dataclass(frozen=True)
class Scope:
    order: str | None
    mentions: tuple[Mention, ...]
    money: tuple[tuple[int, int], ...]
    read: bool
    refund: bool
    hold: str | None
    bound_amount: int | None = None
    start: int = 0

    def planning_text(self, raw: str) -> str:
        """Drop only a standalone old-order prefix and normalize one verified ID slot."""
        if self.order and not _ORDER.fullmatch(self.order):
            m = next(m for m in self.mentions if m.role == "order")
            return raw[self.start : m.start] + "ZZ00" + raw[m.end :]
        return raw[self.start :]

    @property
    def question(self) -> str | None:
        if self.hold:
            return None
        if self.read:
            return "request"
        if not self.refund:
            return None
        if not self.order:
            return "details"
        return "amount" if not self.money else "intent"


def mentions(text: str) -> tuple[Mention, ...]:
    result = []
    money_spans = tuple(match.span() for match in _MONEY.finditer(text))
    for match in _ID.finditer(text):
        token = match[0]
        if any(match.start() >= start and match.end() <= end for start, end in money_spans):
            continue
        if not any(c.isdigit() for c in token):
            continue
        before, after = text[: match.start()], text[match.end() :]
        if (
            not re.search(r"订单编号(?:为|是)?\s*$", before) and _BEFORE.search(before)
        ) or _AFTER.search(after):
            role = "context"
        elif _ORDER.fullmatch(token):
            role = "order"
        elif _HOST_ORDER.fullmatch(token) and _host_order_context(text, match):
            role = "order"
        elif not token.isdecimal() or (
            (
                re.search(r"(?:订单号?|单号|查一下|\border|balance of)\s*[:：#]?\s*$", before, re.I)
                or re.match(r"^\s*(?:的)?余额", after)
            )
            and not re.match(r"^\s*(?:元|角|毛|分|块|件|[.%]|yuan|items?)", after, re.I)
        ):
            role = "unsupported"
        else:
            continue
        result.append(Mention(*match.span(), role))
    return tuple(result)


def _host_order_context(text: str, match: re.Match[str]) -> bool:
    """Accept host-valid IDs only when nearby words bind them to an action."""
    token = match[0]
    if not any(char.isdigit() for char in token):
        return False
    before, after = text[: match.start()], text[match.end() :]
    if re.match(r"\s*(?:元|块|角|毛|分|件|%|％|yuan\b|cents?\b|items?\b)", after, re.I):
        return False
    if re.search(
        r"(?:订单号?|单号|\b(?:order|balance\s+of|check|look\s*up|inspect|for|on)|"
        r"查|查询|核对|退|退款|返还|还给我)\s*[:：#]?\s*$",
        before,
        re.I,
    ):
        return True
    if before.strip() and not re.search(r"[。！？,，;；!?]\s*$", before):
        return False
    return bool(
        re.match(
            r"\s*(?:请|帮我|麻烦|退|退款|返还|还给我|查|查询|核对|"
            r"\b(?:refund|return|check|look\s*up|inspect|show|balance)\b)",
            after,
            re.I,
        )
    )


def _correction_amount(text: str, money: tuple[tuple[int, int], ...]) -> int | None:
    """Bind direction, not just the occurrence of a correction word."""
    if len(money) != 2 or _FACTOR.search(text) or _COUNT.search(text) or _UNIT.search(text):
        return None
    first, second = money
    between = text[first[1] : second[0]].strip()
    before, after = text[: first[0]].strip(), text[second[1] :].strip()
    if re.search(
        r"条款|示例|说明|样例|政策|[?？]|[+−/]|负|"
        r"\b(?:example|policy|sample|guide|or|and)\b",
        text,
        re.I,
    ):
        return None
    if re.fullmatch(r"(?:instead of|rather than|而非|而不是)", between, re.I):
        if not re.search(r"(?:\brefund(?: me)?|请退(?:我|款)?)$", before, re.I):
            return None
        target = 0
    elif re.fullmatch(
        r"[,，]?\s*(?:请|现在|现)?\s*(?:改为|改成|调整为|调整成|改退|现在退|"
        r"change to|now refund|now return)",
        between,
        re.I,
    ):
        if not (
            re.search(r"(?:退(?:我|款)?|\brefund(?: me)?)$", before, re.I)
            or re.fullmatch(r"[,，]?\s*(?:请|麻烦)?退款[。.!！]?", after)
        ):
            return None
        target = 1
    else:
        return None
    if not re.fullmatch(
        r"(?:[,，]?\s*(?:请|麻烦)?退款|(?:on|for)\s+[A-Za-z0-9_-]+)?[。.!！]?", after, re.I
    ) or re.search(r"[\d.负−-]$", text[: first[0]]):
        return None
    values = [amounts(text[start:end]) for start, end in money]
    if any(len(value) != 1 for value in values) or values[0] == values[1]:
        return None
    if not _PAY.search(text) or _READ.search(text):
        return None
    return values[target][0]


def _arithmetic(text: str, money: tuple[tuple[int, int], ...]) -> tuple[str | None, int | None]:
    if _APPROX.search(text) or _UNSUPPORTED.search(text):
        return "amount_scope", None
    factors = list(_FACTOR.finditer(text))
    counts = list(_COUNT.finditer(text))
    if len(counts) > 1 and not (
        len(counts) == 2
        and _EQUAL.search(text)
        and not _UNIT.search(text)
        and not re.search(r"和|以及|\band\b", text[counts[0].end() : counts[1].start()], re.I)
    ):
        return "amount_scope", None
    # Two amounts need a host-owned correction parser. A planner must never
    # decide which amount is current merely because a correction word appears.
    # Keeping the whole request unresolved also prevents a coincidental grant
    # from turning an old amount into an executable proposal.
    if len(money) > 1:
        corrected = _correction_amount(text, money)
        if corrected is not None:
            return None, corrected
        return "amount_scope", None
    if not factors:
        return None, None
    if len(factors) != 1 or len(money) != 1 or counts:
        return "amount_scope", None
    factor = factors[0]
    start, end = money[0]
    # Only accept an explicit relation to a single sum, or a separate command
    # such as "总额 96 元，退四分之一". No residual factor may scale a payment.
    if factor.end() <= start:
        bound = re.fullmatch(r"\s*(?:of|的)\s*", text[factor.end() : start], re.I)
    else:
        bound = re.fullmatch(
            r"\s*(?:的|[，,。;；.]?\s*(?:请|我要|只)?退(?:回|款)?(?:它的)?|"
            r"[.,;]?\s*(?:please\s+)?(?:refund|return)(?:\s+a)?)\s*",
            text[end : factor.start()],
            re.I,
        )
    if bound and "％" not in text:
        values = amounts(normalize(text))
        if len(values) == 1:
            return None, values[0]
    # A separated damage description may contain fractions. It is safe to
    # retain the literal only when the classifier agrees on the same amount.
    clause = next((c for c in _CLAUSE.split(text) if _FACTOR.search(c)), "")
    if clause and not _PAY.search(clause) and not _MONEY.search(clause):
        literal = amounts(text[start:end])
        if len(literal) == 1:
            return None, literal[0]
    return "amount_scope", None


def inspect_request(text: str) -> Scope:
    validate_request(text)
    ids = mentions(text)
    orders = [text[m.start : m.end] for m in ids if m.role == "order"]
    old = _OLD_PREFIX.match(text)
    start = 0
    if (
        old
        and len(ids) == 2
        and ids[0].role == "context"
        and ids[0].end <= old.end()
        and ids[1].role == "order"
        and ids[1].start >= old.end()
        and text[ids[0].start : ids[0].end] != orders[0]
    ):
        start = old.end()
    money = tuple(m.span() for m in _MONEY.finditer(text))
    read = any(p.search(text) for p in (_READ, _QUERY, _STATUS, _STATUS_QUERY, _READ_MORE))
    refund = bool(_PAY.search(text))
    hold = None
    bound = None
    if _CANCEL.search(text) or _INDIRECT.search(text) or _MULTIPLE.search(text):
        hold = "non_immediate"
    elif any(m.role != "order" and m.start >= start for m in ids) or len(orders) > 1:
        hold = "order_scope"
    elif read:
        # A read and a write in one message have two possible side effects.
        # Route the complete message to clarification before either tool can
        # run. This covers Chinese conjunctions as well as English forms.
        if len(money) > 1 and _CORRECTION.search(text):
            hold = "amount_scope"
        elif (
            refund
            and not _DENY_PAY.search(text)
            and not (
                _STATUS_QUERY.search(text)
                and not _WRITE_REQUEST.search(text)
                and not (money and re.search(r"退(?:款)?\s*(?:[，,。]|$)", text))
            )
        ):
            hold = "mixed_request"
        else:
            explicit = _CURRENT.search(text)
            if (
                _DENY_READ.search(text)
                or (orders and _NON_ORDER_READ.search(text))
                or _NO_READ.search(text)
                or _PAST_READ.search(text)
                or not explicit
            ):
                hold = "read_scope"
            elif not _DENY_PAY.search(text) and _WRITE_REQUEST.search(text):
                hold = "mixed_request"
    elif _DONE.search(text) or _DENY_PAY.search(text):
        hold = "non_immediate"
    elif refund:
        hold, bound = _arithmetic(text, money)
    return Scope(
        orders[0] if len(orders) == 1 else None, ids, money, read, refund, hold, bound, start
    )
