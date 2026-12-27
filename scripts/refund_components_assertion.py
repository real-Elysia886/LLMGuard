"""Only a current, first-hand assertion can support a component clarification.

These checks can remove support. They never create a request or reinterpret a
rejected amount. They consume the complete predicate, without deleting words.
"""

from __future__ import annotations

import re

from scripts.refund_components_consensus import risk, screen
from scripts.refund_components_state import CUES, NEGATIVE
from scripts.refund_contrast_scope import marks

# Hedges and attribution can scope over the whole fault. In English an unknown
# opening -ly adverb must not inherit the polarity of the clause that follows.
ATTRIBUTION = re.compile(
    r"(?:标签|牌子|旁注|纸条|标牌|字样|注释|印字|备注|据悉|推测|预计|怀疑|传言|传出|传来|"
    r"或许|想必|兴许|大约|多半|没准|似乎|看似|若是|一旦|万万|要是|例如|举例|疑似|"
    r"描述|引述|文字|曾经|原先|当时|早先|以前|上次)|"
    r"(?:印|标|题|录|注|刻|贴|注明|记)(?:注|着|示|的)?(?:[为是]|内容)|"
    r"\b(?:suppose|supposed|line|notice|text|label|rumou?r|caption|sign|legend|report|"
    r"claims?|notes?|descriptions?|once said|suggests?|example|demo|suspect|appears?|"
    r"sounds like|possibly|chances|likely|unconfirmed|previously|formerly|used to)\b"
)
MODIFIER = re.compile(
    r"^(?!(?:badly|barely|nearly|completely|extremely|really|totally|constantly|repeatedly|immediately|slowly|suddenly|slightly|always|occasionally) )[a-z]+ly "
)
REVERSAL = re.compile(
    r"又好|转好|恢复|已(?:经)?.{0,7}(?:清楚|清晰|稳了|牢了|修|换新|解决|处理|弄好|补好|补平|正常|消除|排除|好用)|"
    r"好在|幸好|最终|后来|现在.{0,8}(?:行了|能用|没|可以|不再)|不再|已无|不复存在|"
    r"\b(?:resolved|sorted|rectified|back to normal|fine|thankfully|fortunately|since then|"
    r"healed|fixed|repaired|again now|gone away|all good|cleared up|used to|recovered|past issue)\b"
)
ATTRIBUTE = re.compile(
    r"是.{1,8}的$|[颜花]色.{0,3}$|色的?$|"
    r"\b(?:is|are|looks?|seems?|was|were) (?:all |pale |bright |dark |light |plain )?"
    r"(?:red|white|black|yellow|orange|green|blue|brown|pink|grey|gray|purple|silver|gold|wooden|metal|plastic)$"
)


def assertion(tail, lang, table):
    why = screen(tail, lang, table)
    if why:
        return why
    if ATTRIBUTION.search(tail) or MODIFIER.search(tail):
        return "indirect_fault"
    if REVERSAL.search(tail):
        return "possible_recovery"
    if risk(tail) == "unclear" or (
        NEGATIVE.search(tail) and CUES[6].search(tail) and not CUES[7].search(tail)
    ):
        return "ambiguous_negation"
    # The trained token lexicon is independent of this order. A leading off-topic phrase
    # cannot be ignored because a downstream fault is recognizable.
    terms = list(marks(tail, table))
    if terms and terms[0][1] == "other":
        return "unexplained_modifier"
    if ATTRIBUTE.search(tail) and not (CUES[4].search(tail) or CUES[9].search(tail)):
        return "descriptive_attribute"
    return None
