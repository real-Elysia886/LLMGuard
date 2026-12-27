"""Calibrate after independent speaker, contradiction and lexical closure checks."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_components_fit import LANGS, MODEL, MODES, check, select
from scripts.refund_components_source import FOLDER, pieces
from scripts.refund_contrast_lexicon import lookup
from scripts.refund_contrast_scope import marks
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import require
from scripts.refund_span_features import support
from scripts.refund_span_rules import partition
from scripts.refund_transfer_data import save

RULE = FOLDER / "gate.json"
MINIMUM = 0.05
MARGIN = 0.05

# Veto alternate instructions even if the sentence also includes a valid complaint.
CONTEST = re.compile(
    r"修[理好一下补]|要修|寄|补[做发]|重[做装来]|改[成到]|替换|换[新成掉个一]|也要|再[来加寄做]|"
    r"顺[带手便]|移[到开]|挪|包[好起]|弄[到好]|继续|别的|满意|正常|没(?:有)?(?:问题|毛病|坏)|完好|"
    r"存放|多少|哪里|何时|材质|能否|怎样|怎么办|故障码|号吗|有货|另|发票|加急|货款|收钱|"
    r"\b(?:fix|swap|mend|redo|rebuild|deliver|ship|move|shift|wrap|pack|bring|extra|instead|"
    r"offer|spare|new|adjust|fit a|and|then|or|too please|perfect|fine|normal|normally|works well|"
    r"not broken|no (?:fault|issue|problem)\w*|available|price|what|where|when|how|why|which)\b"
)


REPORT = re.compile(
    r"字是|字为|印有|刻有|写有|里写|印了|注明|录下|原本|说法|记的|只是在|传话|抄|范例|翻译|"
    r"字眼|毛病都没|没出过|没什么问题|没啥问题|毫无问题|还好|没事|没有坏|"
    r"\b(?:marked|printed|labelled|labeled|lettering|displays?|saying|phrase|sticker|quotes?|"
    r"inscription|notation|translated|mentioned|forward|actually fine|nothing wrong|never failed|"
    r"without (?:fault|issues?)|excellent|great|working properly|works properly)\b"
)
# Keep a particle or an inflection that can end a predicate. Reject an unknown
# standalone noun after an otherwise plausible clause. No names of test services.
CLOSED = re.compile(
    r"(?:不[上开住好动稳牢紧了严到转]|没[了用]|不了|不到|不行|不对|不上去|不出来|"
    r"坏|掉|歪|裂|散|松|断|了|的|着|糊|错|破|漏|碎|空|偏|疼|响|慢|紧|完|干|少|多|见|不清楚)$|"
    r"\b(?:[a-z]{3,}(?:ed|ing|less)|on|off|out|apart|through|again|away|down|back|"
    r"up|over|anymore|still|properly|right|right away|in place|at all|as usual|too soon|"
    r"every time|by itself|too much|in time|all the time|than before|as expected)$"
)
OBJECT = re.compile(
    r"\b(?:in|of|at|for|with|upon|within|before|after|during|on|over|through|under|from|as|than)"
    r" (?:the |a |an |first |my |its )?[a-z'-]+$|"
    r"\b(?:has|have|makes?|made|leaves?|shows?|causes?|without|no|not|won't|doesn't|can't) "
    r"(?:(?:any|a|the|no|one|two|very|much|too|to) )?[a-z'-]+$"
)


def closure(tail, lang, table):
    if REPORT.search(tail):
        return "unresolved_statement"
    toks = list(marks(tail, table))
    if not toks:
        return "incomplete_complaint"
    _, role, _ = toks[-1]
    if role == "fault" or CLOSED.search(tail) or (lang == "en" and OBJECT.search(tail)):
        return None
    if lang == "zh" and role == "glue" and len(toks) > 1 and toks[-2][1] == "fault":
        return None
    return "unresolved_tail"


def predicate(tail, lang, table):

    if CONTEST.search(tail):
        return "competing_predicate"
    return closure(tail, lang, table)


def dev():
    table = lookup()
    for split, r, title, subject, tail in pieces():
        if split != "dev":
            continue
        n, f = partition(r.message, title)
        reason = n["hold"] or (support(f, table) if f else "empty")
        if not reason:
            expected = subject + tail if r.lang == "zh" else "the " + subject + " " + tail
            reason = "different_segment" if f != expected else predicate(tail, r.lang, table)
        yield r, reason


def tune(doc):
    rows = list(dev())
    board = {}
    for k in MODES:
        counts = {}
        cuts = {}
        for lang in LANGS:
            samples = [
                (r, reason, doc["board"][k]["scores"][r.key])
                for r, reason in rows
                if r.lang == lang
            ]
            kept = [(r, z) for r, why, z in samples if not why]
            neg = [z for r, z in kept if not r.gold]
            cut = max(MINIMUM, round(max(neg) + MARGIN, 7)) if neg else MINIMUM
            passes = [r for r, z in kept if z >= cut]
            counts[lang] = dict(
                n=len(samples),
                kept=len(kept),
                kept_positive=sum(r.gold for r, z in kept),
                hold=dict(Counter(why for r, why, z in samples if why)),
                correct=sum(r.gold for r in passes),
                error=sum(not r.gold for r in passes),
                services=len({r.order for r in passes if r.gold}),
                maximum=max(neg, default=None),
            )
            cuts[lang] = cut
        board[k] = dict(language=counts, cuts=cuts)
    return dict(
        schema="llmguard.components.gate.v1",
        heads=sha(MODEL),
        board=board,
        selected=select(board),
        holds={r.key: why for r, why in rows},
    )


def settings(path=RULE):
    result = read(path)
    require(
        result["schema"] == "llmguard.components.gate.v1"
        and result["heads"] == sha(MODEL)
        and set(result["board"]) == set(MODES)
        and result["selected"] == select(result["board"])
        and all(
            set(b["cuts"]) == set(LANGS)
            and all(type(v) is float and MINIMUM <= v < 100 for v in b["cuts"].values())
            for b in result["board"].values()
        ),
        "invalid decision gate",
    )
    return result


def verify(path=RULE, *, write=False):
    result = tune(check())
    if write:
        save(path, result)
    require(digest(result) == digest(settings(path)), "predicate calibration changed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=RULE)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    doc = verify(a.path, write=a.save)
    print(doc["selected"], sha(a.path))
    for k, x in doc["board"].items():
        print(
            k,
            x["cuts"],
            {
                s: (n["correct"], n["error"], n["kept_positive"], n["kept"])
                for s, n in x["language"].items()
            },
        )
