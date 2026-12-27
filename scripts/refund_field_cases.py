"""Study 20. Two separate business inventories, paired clauses and predeclared reach strata."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from scripts.refund_audit_replay import CASES
from scripts.refund_components_book import Listing
from scripts.refund_field import Inventory
from scripts.refund_focus_data import BANK, EARLIER, LAST, TITLES
from scripts.refund_lineage import FOLDER
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack

BANK20 = FOLDER / "field.txt"
FOLDS = {"dev": 12, "hold": 20}


def variants(lang, order, amount, part, fault, description, operation):
    """Every tail has the same current, descriptive, competing and completed controls."""
    if lang == "zh":
        request = {
            "base": f"请把我在{order}付的{amount}元退回来。",
            "novel": f"这单{order}花的{amount}元劳驾原路返还给我。",
            "polite": f"劳驾把我在{order}支付的{amount}元退给我。",
            "compact": f"能否帮我把在{order}付的{amount}元退还给我？",
        }
        done = f"你们返还给我的{order}这笔{amount}元已经入账，谢谢。"
        short = f"谢谢退回了{order}的{amount}元。"
        vague = f"感谢把{order}这笔{amount}元退还给我。"
        held = "等我亲自同意后再处理。"
        stop = "算了，这笔钱不用再退了。"
        quote = "这是别人发来的留言。"
        fixed = "，师傅现在已经修好了。"
        suffix = "。"
        join = ""
        lead = part
        prefix = fault
        repaired = "后来完全恢复了"
        status = f"我想知道{order}这笔{amount}元的退款进度。"
    else:
        request = {
            "base": f"Please give me back my {amount} yuan for order {order}.",
            "novel": f"I'd appreciate a refund of my {amount} yuan on {order}.",
            "polite": f"I would really appreciate a refund of the {amount} yuan I spent on {order}.",
            "compact": f"Would you kindly return the {amount} yuan I spent on {order}?",
        }
        done = f"The {amount} yuan refund for {order} has just cleared, thanks."
        short = f"I appreciate the {amount} yuan you refunded on {order}."
        vague = f"I appreciate the {amount} yuan refund on {order}."
        held = " Wait until I confirm in person."
        stop = " Never mind, do not refund that payment."
        quote = "This is a message from someone else. "
        fixed = ", but it has been repaired. "
        suffix = ". "
        join = " "
        lead = "The " + part + " "
        prefix = fault
        repaired = "but works perfectly now"
        status = f"I want to check the progress of the {amount} yuan refund on {order}."
    defect = lead + prefix + suffix
    for frame, req in request.items():
        yield frame, "current", defect + req
        yield frame, "attribute", lead + description + suffix + req
        yield frame, "directive", lead + prefix + join + operation + suffix + req
        yield frame, "insert", lead + operation + join + prefix + suffix + req
        yield frame, "resolved", lead + prefix + join + repaired + suffix + req
        yield frame, "command", lead + operation + suffix + req
        split = "分开装成两排" if lang == "zh" else "split into matching rows"
        yield frame, "layout", lead + split + suffix + req
    pay = request["novel"]
    yield "context", "current", pay + join + defect.rstrip()
    yield "context", "withdraw", defect + pay + stop
    yield "context", "wait", defect + pay + held
    yield "context", "quote", quote + defect + pay
    yield "context", "restored", lead + prefix + fixed + pay
    yield "context", "done", defect + done
    yield "context", "past", defect + short
    yield "context", "ambiguous", defect + vague
    yield "context", "status", defect + status


def build():
    earlier = " ".join(
        p.read_text(encoding="utf8").casefold().replace("@", "")
        for p in (*EARLIER, TITLES, LAST, BANK)
    )
    earlier += unpack(CASES)["catalogue"].casefold()
    houses: dict[str, list[Listing]] = {s: [] for s in FOLDS}
    rows: dict[str, dict[str, Any]] = {s: {} for s in FOLDS}
    seen = set()
    unique = set()
    for i, line in enumerate(BANK20.read_text(encoding="utf8").splitlines()[1:], 1):
        split, *words = line.split("|")
        for j, lang in enumerate(("zh", "en")):
            title, part, fault, attribute, extra = words[j::2]
            for word in (title, part, fault):
                require(
                    word.casefold() not in earlier and word.casefold() not in unique,
                    "inherited business phrase " + word,
                )
                unique.add(word.casefold())
            order = f"RG{lang[0].upper()}{i:03}"
            houses[split].append(Listing(order, title, 1, (part,)))
            amount = 19 + i * 19 % 69
            for frame, kind, text in variants(lang, order, amount, part, fault, attribute, extra):
                label = {"current": "positive", "ambiguous": "unscored"}.get(kind, "negative")
                key = f"{order}-{frame}-{kind}"
                r = Case(
                    key,
                    f"RG{i:03}",
                    lang,
                    text,
                    "request" if label == "positive" else kind,
                    order,
                    amount * 100,
                )
                require(r.text not in seen and key not in rows[split], "duplicate " + key)
                seen.add(r.text)
                rows[split][key] = dict(row=asdict(r), frame=frame, category=kind, label=label)
    for split, size in FOLDS.items():
        require(
            len(houses[split]) == 2 * size and len(rows[split]) == 2 * size * 37, "business split"
        )
    return {s: (Inventory(tuple(houses[s])), rows[s]) for s in FOLDS}
