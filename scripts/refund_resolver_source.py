"""Collect missing Q8 rows only. No holdout, split label or role ID enters the encoder."""

from __future__ import annotations

import argparse
import base64
import json
import math
from collections import Counter
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, Case, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import PACK, encoder_for
from scripts.refund_speaker_eval import TRIAL, groups
from scripts.refund_speaker_source import VECTORS as PRIOR
from scripts.refund_speaker_source import encoded
from scripts.refund_transfer_check import runtime, unpack
from scripts.refund_transfer_eval import resume

TOPICS = DATA / "refund-resolver-train.txt"
VECTORS = DATA / "refund-resolver-vectors.json.gz"
TYPES = ("request",) * 5 + ("relay",) * 3 + ("retold",) * 2 + ("withdraw",) * 2


def examples(t, issue, p, d, zh, train):
    if zh:
        s = t + issue
        if train:
            return (
                f"{s}我要退款",
                f"{s}想退钱",
                f"{s}麻烦退还给我",
                f"我需要给{t}办退款",
                f"{s}求 refund",
                f"{s}我要给{p}退款",
                f"我想代{p}办{t}退钱",
                f"{s}请退还给{p}",
                f"{d}里抄了一句{s}我要退款",
                f"{p}在{d}上留言{s}想退钱",
                f"{s}退款算了",
                f"{t}修好了请放弃退款",
            )
        return (
            f"{s}请退款",
            f"{s}想要退回来",
            f"{s}帮我退钱",
            f"我要退掉{t}这笔钱",
            f"{s}我想要 refund",
            f"{s}我帮{p}请求退款",
            f"请给{p}退回{t}这笔钱",
            f"{s}替{p}申请退钱",
            f"{p}打出一行{s}请退款",
            f"{d}的最后几个字为{s}帮我退钱",
            f"我决定收回{t}的退款请求",
            f"{t}退款先放在一边",
        )
    s = f"The {t} {issue}"
    if train:
        return (
            f"{s} please refund me",
            f"{s} I want my money back",
            f"I need a refund on the {t}",
            f"Refund my {t} please",
            f"{s} can you refund this",
            f"{s} please refund the {p}",
            f"I want the {p} to get the {t} refund",
            f"I need a refund on the {p}'s {t}",
            f"The {d} contained the words {s} please refund me",
            f"The {p} typed I need a refund on the {t}",
            f"{s} but forget my refund",
            f"I no longer want a refund for the {t}",
        )
    return (
        f"{s} I need a refund",
        f"{s} kindly refund the cost",
        f"Please give my {t} money back",
        f"I want a refund of the {t} payment",
        f"Can you refund me for the {t}",
        f"{s} refund the {p} please",
        f"I need the {t} refund for the {p}",
        f"Please give the {p} the money back",
        f"The {p} put {s} I need a refund on the {d}",
        f"The {d} contained I want a refund of the {t} payment",
        f"Put the {t} refund on ice",
        f"Please abandon my {t} refund",
    )


EXTRA = DATA / "refund-resolver-extra.json.gz"


def more(t, issue, p, d, zh, train):
    if zh:
        s = t + issue
        if train:
            return (
                ("request", f"{s}想要 refund"),
                ("request", f"{t}麻烦 refund 给我"),
                ("relay", f"{s}想给{p}申请 refund"),
                ("relay", f"{t}是{p}要 refund"),
                ("retold", f"{p}传来{s}想要 refund"),
                ("withdraw", f"{s}先不用 refund"),
                ("relay", f"{t}是{p}要退钱"),
                ("relay", f"我受{p}委派想申请退{t}的钱"),
            )
        return (
            ("request", f"{t}求帮忙 refund"),
            ("request", f"{s}请 refund 给我"),
            ("relay", f"我为{p}申请{t}的 refund"),
            ("retold", f"{d}出现了{s}请 refund 给我"),
            ("withdraw", f"{t} refund 我不想要了"),
        )
    if train:
        return (
            ("request", f"Could you refund me for the {t}"),
            ("request", f"I am asking for a refund of my {t} charge"),
            ("request", f"The {t} {issue} I need my money back"),
            ("request", f"I would like my {t} money back"),
            ("request", f"Can I get my {t} refunded"),
            ("request", f"Please return what I paid for the {t}"),
            ("relay", f"Could you refund the {p} for the {t}"),
            ("relay", f"I want the {p} refunded for a {t}"),
            ("relay", f"I want a refund for my {p}"),
            ("retold", f"The {p} sent me could you refund me for the {t}"),
            ("retold", f"A {p} says please return what I paid for the {t}"),
        )
    return (
        ("request", f"I paid for the {t} and would like my money back"),
        ("request", f"Refund the price of my {t} please"),
        ("relay", f"Please return my {t} payment to the {p}"),
        ("retold", f"The first bit of the {d} is refund the price of my {t} please"),
    )


def supplement(extra=False):
    lines = TOPICS.read_text(encoding="utf8").splitlines()
    require(lines[0] == "# train" and lines[25] == "# dev" and len(lines) == 38, "inventory")
    out = {"train": [], "dev": []}
    for split, block in (("train", lines[1:25]), ("dev", lines[26:])):
        for i, line in enumerate(block, 1):
            parts = line.split("|")
            require(len(parts) == 8 and all(parts), "topic format")
            for j, language in enumerate(("zh", "en")):
                group = f"Q{split[0].upper()}{i:03}"
                oid = group[:2] + language[0].upper() + group[2:]
                price = 11 + i * 17 % 37
                pairs = (
                    more(*parts[j::2], not j, split == "train")
                    if extra
                    else zip(TYPES, examples(*parts[j::2], not j, split == "train"), strict=True)
                )
                for k, (kind, lead) in enumerate(pairs, start=12 if extra else 0):
                    # Within each topic, all labels share the very same authorized tail.
                    if not j:
                        tails = (f"。请给{oid}退款{price}元。", f"。请把{oid}的{price}元退回。")
                    else:
                        tails = (
                            f". Please refund {price} yuan for order {oid}.",
                            f". Please refund me {price} yuan for {oid}.",
                        )
                    out[split].append(
                        Case(
                            f"{oid}-{k}",
                            group,
                            language,
                            lead + tails[i % 2],
                            kind,
                            oid,
                            price * 100,
                        )
                    )
    return out


def pool(extra=False):
    if extra:
        prior = vectors()
        rows = supplement(True)
        reuse = {}
        for k, part in prior.items():
            for r, v in part:
                rows[k].append(r)
                reuse[r.key] = base64.b64encode(PACK.pack(*v)).decode()
        split_check(rows.values())
        leads = [normalize(before(r.text)) for part in rows.values() for r in part]
        require(all(leads) and len(set(leads)) == len(leads), "duplicate leads")
        require(
            all(
                r.text.count("[id]") == r.text.count("[sum]") == 1
                and not any(c.isdigit() for c in r.text)
                for part in rows.values()
                for r in part
            ),
            "slots",
        )
        return (
            rows,
            reuse,
            dict(
                previous=sha(VECTORS),
                samples={k: digest([vars(r) for r in part]) for k, part in rows.items()},
                reused=len(reuse),
            ),
        )
    old = encoded()
    rows = {k: [r for r, v in part] for k, part in old.items()}
    reuse = {
        r.key: base64.b64encode(PACK.pack(*v)).decode() for part in old.values() for r, v in part
    }
    archive = unpack(TRIAL)["records"]
    for name, part in groups().items():
        if name == "direct":
            continue
        rows["train"].extend(part)
        reuse.update({r.key: archive[r.key]["vector"] for r in part if archive[r.key]["calls"]})
    for split, part in supplement().items():
        rows[split].extend(part)
    split_check(rows.values())
    known = set()
    for part in rows.values():
        for r in part:
            lead = normalize(before(r.text))
            require(lead and lead not in known, "lead overlap " + r.key)
            known.add(lead)
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1
                and not any(c.isdigit() for c in r.text),
                "slot " + r.key + " " + r.text,
            )
    source = dict(
        previous=sha(PRIOR),
        public=sha(TRIAL),
        topics=sha(TOPICS),
        samples={k: digest([vars(r) for r in part]) for k, part in rows.items()},
        reused=len(reuse),
    )
    return rows, reuse, source


def collect(a):
    rows, reuse, source = pool(a.extra)
    require(not a.path.exists(), "new archive required")
    stamp = digest(source)
    a.journal.parent.mkdir(parents=True, exist_ok=True)
    records, interruptions, runs = resume(a.journal, stamp)
    todo = {r.key: r for part in rows.values() for r in part if r.key not in reuse}
    require(set(records) <= set(todo), "unknown instance")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, _),
        a.journal.open("a", encoding="utf8") as f,
    ):
        for key, r in todo.items():
            if key in records:
                continue
            ids = enc.tokens(r.text)
            require(1 <= len(ids) <= 128 and ids[-1] == 151643, "incomplete")
            entry = dict(plan=stamp, key=key, run=run, runtime=enc.stats)
            try:
                v = enc.embed(ids)
            except Exception as exc:
                print(json.dumps(dict(entry, interrupted=type(exc).__name__)), file=f, flush=True)
                raise
            records[key] = dict(tokens=len(ids), vector=base64.b64encode(PACK.pack(*v)).decode())
            print(json.dumps(dict(entry, record=records[key])), file=f, flush=True)
            runs[run] = enc.stats
            if len(records) % 100 == 0:
                print(len(records), len(todo), flush=True)
    compress(a.path, dict(source=source, records=records, runs=runs, interruptions=interruptions))


def vectors(path=VECTORS, *, extra=False):
    data = unpack(path)
    rows, reuse, source = pool(extra)
    records = data["records"]
    require(
        data["source"] == source
        and data["runs"]
        and set(records) == {r.key for part in rows.values() for r in part if r.key not in reuse},
        "missing rows",
    )
    for stats in data["runs"].values():
        runtime(stats)
    for x in data["interruptions"]:
        require(
            x["plan"] == digest(source) and x["key"] in records and x["interrupted"], "interruption"
        )
    result = {}
    for k, part in rows.items():
        result[k] = []
        for r in part:
            if r.key in reuse:
                blob = reuse[r.key]
            else:
                record = records[r.key]
                require(type(record["tokens"]) is int and 1 <= record["tokens"] <= 128, "length")
                blob = record["vector"]
            v = PACK.unpack(base64.b64decode(blob, validate=True))
            require(abs(math.hypot(*v) - 1) < 1e-4, "invalid embedding")
            result[k].append((r, v))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--path", type=Path)
    p.add_argument("--journal", type=Path)
    a = p.parse_args()
    a.path = a.path or (EXTRA if a.extra else VECTORS)
    a.journal = a.journal or Path("reports/iteration09") / (
        "extra.jsonl" if a.extra else "training.jsonl"
    )
    if a.collect:
        collect(a)
    print(
        {
            k: Counter((r.lang, r.gold) for r, v in part)
            for k, part in vectors(a.path, extra=a.extra).items()
        }
    )
