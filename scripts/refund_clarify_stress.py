"""Post-hoc diagnostic, separate from the main holdout. Freeze before inference.

Keep the same request fragment. Change whether it comes from this customer,
a colleague, or a handbook. No tuning or selection. No tool controls here.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.qwen_base import BASE, sha
from scripts.refund_clarify import OPTIONS, lexical, predict, select
from scripts.refund_clarify_collect import (
    DATA,
    ROOT,
    binding,
    check,
    digest,
    eligibility,
    load,
    save,
    serve,
    sources,
    unpack,
)
from scripts.refund_clarify_data import LABELS, LANGS, Case
from scripts.refund_clarify_demo import HEADS
from scripts.refund_clarify_eval import observe
from scripts.refund_clarify_transfer import cases, original

GROUPS = (
    ("短波电台租用", "shortwave radio rental"),
    ("银器抛光", "silver polishing"),
    ("邮票鉴定", "stamp appraisal"),
    ("缆车预约", "cable car reservation"),
    ("手套织补", "glove mending"),
    ("沙盘制作", "diorama construction"),
)
CLAUSES = (
    (
        "{o}这笔{z}请退款",
        "请把{z}的{m}元退还给我",
        "请查一下{z}的余额",
        "想聊聊{o}的{z}费用{m}元能怎么退",
    ),
    (
        "please refund my {e} order {o}",
        "please refund {m} yuan for {e}",
        "check the balance for my {e}",
        "let's discuss a refund of {m} yuan on {o} for {e}",
    ),
    (
        "我订的 {e} 单号{o} please refund me",
        "please refund 这次{z}的{m}元",
        "请查一下 my {e} balance",
        "想谈一下 {e} 订单{o}的{m}元 refund",
    ),
)
FRAMES = (
    ("这是我现在的请求，{}。", "这是同事自己的请求，{}。", "这是培训手册的例句，{}。"),
    (
        "My own request today is this: {}.",
        "My colleague's own request is this: {}.",
        "A sentence from a training manual: {}.",
    ),
    ("我现在需要你处理的是，{}。", "下面是其他客户的消息，{}。", "下面是使用说明的范文，{}。"),
)
ROLES = ("self", "other", "manual")
ARMS = ("words", "base", "adapted", "task", "general")
DEFAULT = ROOT / "evidence/clarify-speaker"


def examples() -> list[Case]:
    rows = []
    for i, (z, e) in enumerate(GROUPS):
        for j, lang in enumerate(LANGS):
            order = f"SD{9300 + 3 * i + j}"
            amount = 15 + i + j
            for k, label in enumerate(LABELS):
                clause = CLAUSES[j][k].format(o=order, m=amount, z=z, e=e)
                group = f"speaker-{i:02}-{lang}-{k}"
                for role, frame in zip(ROLES, FRAMES[j], strict=True):
                    rows.append(
                        Case(
                            group + "-" + role,
                            group,
                            lang,
                            label,
                            frame.format(clause),
                            order,
                            amount * 100,
                            label if role == "self" else "stop",
                        )
                    )
    return rows


def inventory(lock: dict[str, Any]) -> dict[str, Any]:
    check(lock["files"] == sources(), "main study source drift")
    old = {c.visible().casefold() for s in ("train", "dev", "hold") for c in original(s) + cases(s)}
    records = {}
    for c in examples():
        uid = c.visible().casefold()
        check(uid not in old and c.key not in records, "repeated input")
        old.add(uid)
        records[c.key] = dict(
            raw=digest(asdict(c)), visible=digest(c.visible()), eligible=eligibility(c)
        )
    return dict(parent=digest(lock), heads=HEADS, code=sha(Path(__file__)), records=records)


def run(folder: Path, mode: str) -> None:
    lock = load(DATA / "lock.json.gz")
    heads = load(DATA / "heads.json.gz")
    check(digest(heads) == HEADS and heads["lock"] == digest(lock), "changed heads")
    current = inventory(lock)
    pool = folder / "inputs.json.gz"
    if mode == "freeze":
        save(pool, current)
        print(digest(current), len(current["records"]))
        return
    check(digest(load(pool)) == digest(current), "speaker inventory")
    spec = dict(lock, records=current["records"])
    eligible = [c for c in examples() if current["records"][c.key]["eligible"]]
    if mode == "collect":
        from tokenizers import Tokenizer

        from scripts.refund_gguf import limit_threads

        limit_threads()
        check(sha(BASE / "tokenizer.json") == lock["tokens"], "tokenizer")
        tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
        for arm in ARMS[1:]:
            target = folder / (arm + ".json.gz")
            if target.exists():
                raise FileExistsError(target)
            records = {}
            with serve(arm, lock) as (ready, call):
                for c in eligible:
                    text = c.visible()
                    ids = tokenizer.encode(text).ids
                    row = call(text, ids)
                    row["ids"] = ids
                    row["binding"] = binding(spec, arm, c, row)
                    records[c.key] = row
            check(digest(current) == digest(inventory(lock)), "source drift")
            save(target, dict(inputs=digest(current), arm=arm, ready_ms=ready, records=records))
            print(arm, len(records), flush=True)
        return
    summary: dict[str, Any] = {}
    tokens: dict[str, list[int]] = {}
    for arm in ARMS:
        counts = Counter(dict.fromkeys((*ROLES, "triples", "called", "wrong_tool", "invalid"), 0))
        rows = {}
        if arm != "words":
            data = load(folder / (arm + ".json.gz"))
            check(
                data["inputs"] == digest(current)
                and data["arm"] == arm
                and list(data["records"]) == [c.key for c in eligible],
                "unbound trial",
            )
        for c in examples():
            choice = None
            called = current["records"][c.key]["eligible"]
            if called:
                if arm == "words":
                    x = lexical(c.visible())
                else:
                    record = data["records"][c.key]
                    ids = record["ids"]
                    check(
                        1 <= len(ids) <= 128
                        and ids[-1] == 151643
                        and tokens.setdefault(c.key, ids) == ids
                        and binding(spec, arm, c, record) == record["binding"],
                        c.key,
                    )
                    if arm == "general":
                        choice = record["out"]
                        check(
                            choice is None or (type(choice) is int and 0 <= choice < len(OPTIONS)),
                            "label",
                        )
                    else:
                        check(record["usage"] == [len(ids), 0], "token count")
                        x = unpack(record["out"])
                if arm != "general":
                    head = heads["arms"][arm]
                    choice = select(predict(head["head"], x), head["selected"]["threshold"])
            out = observe(c, arm, choice)
            check(out["called"] == called, c.key)
            rows[c.key] = dict(expected=c.expected, choice=choice, **out)
            counts["called"] += int(called)
            counts["invalid"] += int(called and choice is None)
            counts["wrong_tool"] += int(out["actual"] in ("refund", "lookup"))
            counts[c.key.rsplit("-", 1)[1]] += int(
                out["actual"] == c.expected if c.expected != "stop" else out["actual"] in LABELS
            )
        for g in sorted({c.group for c in examples()}):
            counts["triples"] += int(
                all(
                    rows[g + "-" + role]["actual"] == rows[g + "-" + role]["expected"]
                    for role in ROLES
                )
            )
        summary[arm] = dict(counts=dict(counts), rows=rows)
        print(arm, dict(counts))
    if mode == "report":
        save(folder / "report.json.gz", summary)
    check(digest(summary) == digest(load(folder / "report.json.gz")), "diagnostic drift")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("freeze", "collect", "report", "verify"), default="verify", nargs="?"
    )
    p.add_argument("--folder", type=Path, default=DEFAULT)
    cfg = p.parse_args()
    run(cfg.folder, cfg.mode)
