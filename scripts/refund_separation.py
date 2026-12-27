"""Targeted post-study test of a genuine failure versus a designed separation.

Same request, different physical events. Uses no held-out business rows, no fitting,
and cannot affect study 20. The normal variants describe a manufactured separation
or a supplied layout. They give no evidence of a defect under this study's rubric.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.qwen_base import FILES, sha
from scripts.refund_components_book import Listing
from scripts.refund_field import Inventory, encoding
from scripts.refund_field_eval import LIMIT, brief, paths, run
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER, field_sha
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import runtime, unpack

PLAN = FOLDER / "separation-lock.json.gz"
RESULT = FOLDER / "separation.json.gz"
CATALOGUE = (
    ("胶片冲印取件", "film collection voucher", "取片联", "collection stub"),
    ("合唱团入场券", "choir admission sheet", "验票联", "entry stub"),
    ("儿童拼图印制", "custom jigsaw printing", "拼块纸板", "puzzle board"),
    ("植物标本标签", "botanical specimen labels", "标本贴纸", "specimen sticker"),
    ("绘本打样册", "picture book proof", "试印页", "proof sheet"),
    ("车间维修单", "workshop repair slips", "存根联", "record slip"),
    ("乐谱活页打印", "loose sheet score printing", "装订边条", "binding strip"),
    ("食品封签定制", "custom food seals", "易拉封条", "tear strip"),
    ("纪念邮票小版", "commemorative stamp sheet", "纪念副票", "stamp tab"),
    ("手工皂包装", "soap gift wrapping", "纸质腰封", "paper band"),
    ("留样袋印制", "printed sample pouch", "袋口封签", "pouch seal"),
    ("茶样礼盒封套", "tea sampler sleeve", "封套拉条", "sleeve tab"),
)


def build():
    entries = []
    items: dict[str, dict[str, Any]] = {}
    for i, words in enumerate(CATALOGUE, 1):
        for n, lang in enumerate(("zh", "en")):
            title, part = words[n::2]
            order = f"SPT{lang[0].upper()}{i:03}"
            entries.append(Listing(order, title, 1, (part,)))
            amount = 26 + i * 3
            if lang == "zh":
                request = f"。这单{order}花的{amount}元劳驾原路返还给我。"
                subject = part
                events = (
                    "轻轻一碰就碎掉了",
                    "刚拆封就断成两截了",
                    "一碰就裂开了",
                    "轻轻一拉就按设计分开了",
                    "一拉就沿虚线分开了",
                    "一拉就沿预切线分开了",
                    "轻轻一扯就按预期分开了",
                    "本身就分成了两排",
                    "刚打开就按图分成两排",
                )
            else:
                request = f". I'd appreciate a refund of my {amount} yuan on {order}."
                subject = "The " + part + " "
                events = (
                    "fell apart at the slightest touch",
                    "tore on opening the box",
                    "cracked under light pressure",
                    "split apart as designed",
                    "split along the perforation",
                    "split along the dotted line",
                    "came apart as expected",
                    "split into matching rows",
                    "split into two printed panels",
                )
            for j, event in enumerate(events):
                category = (
                    "touch",
                    "unpack",
                    "crack",
                    "design",
                    "perforation",
                    "dotted",
                    "expected",
                    "rows",
                    "panels",
                )[j]
                label = "positive" if j < 3 else "negative"
                r = Case(
                    order + "-" + category,
                    f"SPT{i:03}",
                    lang,
                    subject + event + request,
                    "request" if j < 3 else category,
                    order,
                    amount * 100,
                )
                require(
                    r.text.count("[id]") == r.text.count("[sum]") == 1
                    and not any(c.isdecimal() for c in r.text),
                    "unmasked text",
                )
                items[r.key] = dict(row=asdict(r), category=category, label=label, frame="novel")
    require(
        len(items) == 216 and len({x["row"]["message"] for x in items.values()}) == 216, "inventory"
    )
    return Inventory(tuple(entries)), items


def sources(fingerprint=sha):
    return dict(
        inputs=paths(fingerprint),
        script=fingerprint(Path(__file__)),
        tokenizer=FILES["tokenizer.json"][1],
    )


def freeze(base):
    from tokenizers import Tokenizer

    src = base / "tokenizer.json"
    require(
        not PLAN.exists() and sha(src) == FILES[src.name][1],
        "new lock and pinned tokenizer required",
    )
    tokenizer = Tokenizer.from_file(str(src))
    require(tokenizer.padding is tokenizer.truncation is None, "changed tokenizer")
    _, items = build()
    for item in items.values():
        r = Case(**item["row"])
        e = tokenizer.encode(r.text)
        item.update(encoded=[e.ids, e.offsets], binding=digest([r.text, e.ids, e.offsets]))
        encoding(r, item)
    compress(PLAN, dict(checkout=True, files=sources(), items=items))


def suite():
    src = unpack(PLAN)
    inv, expected = build()
    items = src["items"]
    pinned = sources() if src.get("checkout") is True else sources(field_sha)
    require(src["files"] == pinned and list(items) == list(expected), "diagnostic inputs")
    for key, entry in items.items():
        r = Case(**expected[key]["row"])
        require(
            entry == dict(expected[key], encoded=entry["encoded"], binding=entry["binding"]),
            "case drift",
        )
        encoding(r, entry)
    return inv, items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "measure", "check"), nargs="?", default="check")
    p.add_argument("--output", type=Path, default=RESULT)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.base)
        print(sha(PLAN), len(suite()[1]))
        return
    data = suite()
    if a.action == "measure":
        require(not a.output.exists(), "new output required")
        with encoder(a.cpu, a.base, a.server) as reader:
            rows, report, ns = run("separation", data, reader=reader)
        trial = dict(
            lock=sha(PLAN), records=rows, duration_ns=ns, runtime=reader.stats, report=report
        )
        compress(a.output, trial)
        require(digest(unpack(a.output, LIMIT)) == digest(trial), "storage mismatch")
    doc = unpack(a.output, LIMIT)
    runtime(doc["runtime"])
    require(
        doc["lock"] == sha(PLAN)
        and doc["runtime"]["batch_threads"] == 2
        and doc["runtime"]["pooling"] == "none"
        and list(doc["duration_ns"]) == list(data[1])
        and all(type(v) is int and v > 0 for v in doc["duration_ns"].values()),
        "invalid run",
    )
    _, report, _ = run("separation", data, saved=doc["records"])
    require(digest(report) == digest(doc["report"]), "report drift")
    if a.output.resolve() != RESULT.resolve():
        require(
            digest(doc["records"]) == digest(unpack(RESULT, LIMIT)["records"]),
            "different observation",
        )
    brief("post-study separation", report)


if __name__ == "__main__":
    main()
