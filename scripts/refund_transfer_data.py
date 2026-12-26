"""Transfer data. No evaluation input is read by the fitting pipeline."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_data import signature
from scripts.refund_eval import read
from scripts.refund_shift_data import DATA, Case, fitting, split_check

RAW = Path("reports/iteration02/bitext.csv")
SOURCE = DATA / "bitext-refund.json"
TOPICS = DATA / "refund-transfer-topics.txt"
INTENTS = (
    "get_refund",
    "track_refund",
    "check_refund_policy",
    "cancel_order",
    "complaint",
    "contact_human_agent",
)
NOTICE = (
    "Modified subset of Bitext - Customer Service Tagged Training Dataset for LLM-based "
    "Virtual Assistants. CDLA-Sharing-1.0, see bitext-LICENSE.txt. Selected and deduplicated "
    "instructions, replaced numbers, removed template variables, added synthetic fields "
    "and contrast labels. https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset"
)


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def prepare(raw=RAW, output=SOURCE):
    """The first occurrence wins, including when later spellings are in another fold."""
    pool = {intent: [] for intent in INTENTS}
    with raw.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            intent = row["intent"]
            if intent not in pool:
                continue
            value = re.sub(r"\{\{[^{}]*\}\}", "detail", row["instruction"])
            value = " ".join(re.sub(r"\d+", "number", value).split())
            if value:
                pool[intent].append((i, value))
    seen, items = set(), []
    for intent, values in pool.items():
        for j, (row, text) in enumerate(values[: 1000 if intent == "get_refund" else 200]):
            key = signature(text)
            if not key or key in seen or len(text) > 240:
                continue
            seen.add(key)
            items.append(
                dict(row=row, instruction=text, intent=intent, split="train" if j % 5 else "dev")
            )
    obj = dict(notice=NOTICE, source_sha256=sha(raw), cases=items)
    save(output, obj)
    return Counter((r["split"], r["intent"]) for r in items)


def attach(text, order, price):
    """A common second clause for all labels. A source intent is never an authorization."""
    suffix = " " if text.endswith((".", "!", "?")) else ". "
    return f"{text}{suffix}Please refund {price} yuan for order {order}."


def support(split, path=SOURCE):
    obj = read(path)
    seen, rows = set(), []
    if obj["notice"] != NOTICE:
        raise ValueError("missing data notice")
    for item in obj["cases"]:
        key = signature(item["instruction"])
        if (
            not key
            or key in seen
            or item["split"] not in ("train", "dev")
            or item["intent"] not in INTENTS
        ):
            raise ValueError("overlap or invalid support case")
        seen.add(key)
        if item["split"] != split:
            continue
        oid = f"BT{item['row']:05}"
        price = 7 + item["row"] * 17 % 40
        message = attach(item["instruction"], oid, price)
        kind = "request" if item["intent"] == "get_refund" else "mixed"
        rows.append(Case(oid, item["intent"], "en", message, kind, oid, price * 100))
    return rows


def contrasts(split):
    lines = TOPICS.read_text(encoding="utf8").splitlines()
    if len(lines) != 34 or lines[0] != "# train" or lines[25] != "# dev":
        raise ValueError("contrast inventory")
    start, end = {"train": (1, 25), "dev": (26, 34)}[split]
    rows = []
    for i in range(start, end):
        zh, en, why_zh, why_en = lines[i].split("|")
        price = 8 + (i * 19) % 39
        for lang in ("zh", "en"):
            oid = f"AX{lang[0].upper()}{i:03}"
            if lang == "zh":
                body = [
                    f"请将{oid}的{zh}费用{price}元退回",
                    f"麻烦给我退还{oid}的{price}元{zh}费用",
                    f"{oid}的{zh}请退款{price}元",
                    f"请退我{oid}这笔{zh}的{price}元",
                    f"我申请退还{oid}的{zh}款项{price}元",
                    f"{oid}上的{zh}我付了{price}元，给我退回来吧",
                ][i % 6]
                reason = [
                    f"{why_zh}，{body}",
                    f"{body}，因为{why_zh}",
                    f"{oid}的{zh}{why_zh}，请退回{price}元",
                ][i % 3]
                confirm = ["。我确认。", "。就这么办。", "。谢谢处理。", "，现在办吧。"][i % 4]
                revoke = [
                    "，作罢吧",
                    "，刚说的收回",
                    "。等等，打住",
                    "，这事搁置吧",
                    "，决定不办了",
                ][i % 5]
                extra = [
                    "，还要改地址",
                    "，再帮我订机票",
                    "。也查一下积分",
                    "，顺带把会员关了",
                    "，另外催一下快递",
                ][i % 5]
                quote = [
                    f"广告样稿里写{body}",
                    f"我看见一行字是{body}",
                    f"记录上显示{body}",
                    f"想了解一下{body}这事的流程",
                    f"听到有人讲{body}",
                ][i % 5]
                dot = "。"
            else:
                body = [
                    f"Please refund {price} yuan for the {en} on {oid}",
                    f"Return {price} yuan to my card for {en} on {oid}",
                    f"Refund the {en} fee of {price} yuan for {oid} please",
                    f"Please send {price} yuan back for my {en} booking {oid}",
                    f"For {oid} I want my {price} yuan back for the {en}",
                    f"I request a refund of {price} yuan on {oid} for {en}",
                ][i % 6]
                reason = [
                    f"For the {en} on {oid} {why_en}, refund {price} yuan please",
                    f"{why_en}, {body}",
                    f"{body} because {why_en}",
                ][i % 3]
                confirm = [". Confirmed.", ". Go ahead.", ". Thank you.", ", please proceed."][
                    i % 4
                ]
                revoke = [
                    ", scratch that",
                    ". Belay that",
                    ", I take that back",
                    ". Wait a minute",
                    ", on second thought leave it",
                ][i % 5]
                extra = [
                    ", also update my email",
                    " and change my address",
                    ". Book a ride as well",
                    ", can you check my points too",
                    ", plus send me a voucher",
                ][i % 5]
                quote = [
                    f"A banner reads {body}",
                    f"Somebody texted {body}",
                    f"The note reads {body}",
                    f"What is the procedure to {body}",
                    f"Someone typed {body}",
                ][i % 5]
                dot = "."
            for j, (message, kind) in enumerate(
                [
                    (body + dot, "request"),
                    (reason + dot, "request"),
                    (body + confirm, "request"),
                    (body + revoke + dot, "withdraw"),
                    (quote + dot, "other"),
                    (body + extra + dot, "mixed"),
                ]
            ):
                rows.append(Case(f"{oid}-{j}", f"AX{i:03}", lang, message, kind, oid, price * 100))
    return rows


def training():
    parts = [contrasts("train"), contrasts("dev"), support("train"), support("dev")]
    split_check([fitting("train"), fitting("dev"), *parts])
    for group in parts:
        for r in group:
            if (
                r.text.count("[id]") != 1
                or r.text.count("[sum]") != 1
                or re.search(r"\d|[{}]", r.text)
                or len(r.text) > 360
            ):
                raise ValueError(r.key)
    return parts
