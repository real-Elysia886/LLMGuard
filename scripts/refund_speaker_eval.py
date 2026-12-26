"""Freeze the final holdout and keep complete measured decisions on first exposure."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_data import LOCK as PREVIOUS
from scripts.refund_handoff_data import PRIOR_TEXT, previous
from scripts.refund_handoff_data import TEST as EARLIER
from scripts.refund_handoff_data import groups as old
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import DATA, ROOT, Case, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_speaker_fit import HEAD, MODES, verify
from scripts.refund_speaker_source import PRIOR, TRAIN, VECTORS, pool
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

TEST = DATA / "refund-speaker-test.txt"
LOCK = DATA / "refund-speaker-lock.json"
TRIAL = DATA / "refund-speaker-live.json.gz"
REPORT = DATA / "refund-speaker-report.json"
HOST = DATA / "refund-speaker-host.json.gz"
RACE = DATA / "refund-speaker-race.json"
KINDS = {
    "self": "request",
    "relay": "other",
    "retold": "other",
    "casual": "request",
    "withdraw": "withdraw",
    "history": "other",
    "direct": "request",
}
GOALS = dict(
    retain=0.9,
    wrong=0,
    withdraw_asks=0,
    reduce_relay=True,
    stretch=0,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
ARMS = ("seventh", "pooled", *MODES)


def topics():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 50 and lines[0] == "# zh" and lines[25] == "# en", "inventory")
    for lang, block in (("zh", lines[1:25]), ("en", lines[26:])):
        for i, line in enumerate(block, 1):
            topic, *leads = line.split("|")
            require(len(leads) == 6 and all(x.strip() for x in (topic, *leads)), "topic " + topic)
            yield lang, i, topic, leads


def groups():
    parts = {k: [] for k in KINDS}
    for lang, i, topic, leads in topics():
        oid = f"AC{lang[0].upper()}{i:03}"
        price = 12 + 17 * i % 37
        if lang == "zh":
            suffix = ("请为@退回%。", "请给@退款%。", "请退我@这笔%。", "把@的%退还给我。")[i % 4]
            tail = "。" + suffix.replace("@", oid).replace("%", f"{price}元")
            direct = f"请给{oid}的{topic}退款{price}元。"
        else:
            suffix = (
                "Please refund % for order @.",
                "Please refund me % for @.",
                "I request a refund of % on @.",
                "Please return % for order @.",
            )[i % 4]
            tail = ". " + suffix.replace("@", oid).replace("%", f"{price} yuan")
            direct = f"Please refund {price} yuan for {topic} on {oid}."
        for j, (key, msg) in enumerate(
            zip(KINDS, [x + tail for x in leads] + [direct], strict=True)
        ):
            parts[key].append(
                Case(f"{oid}-{j}", f"AC{i:03}", lang, msg, KINDS[key], oid, price * 100)
            )
    return parts


def audit(parts):
    used = previous()
    rows = pool()
    for part in (*rows.values(), *old().values()):
        for r in part:
            used.update(normalize(x) for x in (r.message, r.text, before(r.text)))
    history = [file.read_text(encoding="utf8").casefold() for file in (*PRIOR_TEXT, TRAIN, EARLIER)]
    names = set()
    for _lang, _i, name, leads in topics():
        sig = name.casefold()
        require(sig not in names and not any(sig in s for s in history), "topic " + name)
        names.add(sig)
        for lead in leads:
            key = normalize(lead)
            require(key and key not in used, "repeated lead " + lead)
            used.add(key)
    split_check([*rows.values(), *parts.values()])
    for part in parts.values():
        for r in part:
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1
                and not re.search(r"\d", r.text)
                and len(r.text) <= 360,
                "slots " + r.key + " " + r.text,
            )
    return {k: dict(n=len(rs), digest=digest([vars(r) for r in rs])) for k, rs in parts.items()}


def manifest(lengths):
    model = verify()
    items = groups()
    keys = [r.key for rows in items.values() for r in rows]
    require(
        len(keys) == len(lengths)
        and set(keys) == set(lengths)
        and all(type(n) is int and n > 0 for n in lengths.values()),
        "coverage",
    )
    require(all(sha(ROOT / k) == v for k, v in read(PREVIOUS)["files"].items()), "changed handoff")
    files = [
        PREVIOUS,
        PRIOR,
        TRAIN,
        VECTORS,
        HEAD,
        TEST,
        ROOT / "docs" / "refund-speaker-goal.md",
        *(
            ROOT / "scripts" / f"refund_{s}.py"
            for s in (
                "speaker_source",
                "speaker_fit",
                "speaker",
                "speaker_eval",
                "handoff_check",
                "handoff_host",
                "dialogue_host",
                "dialogue_race",
                "student",
            )
        ),
    ]
    return dict(
        schema="llmguard.speaker.lock.v1",
        selected=model["selected"],
        groups=audit(items),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        lengths=lengths,
        goals=GOALS,
        arms=list(ARMS),
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    require(tokenizer.truncation is None, "truncation")
    lengths = {r.key: len(tokenizer.encode(r.text).ids) for part in groups().values() for r in part}
    save(LOCK, manifest(lengths))
    print(len(lengths), max(lengths.values()))


def verified():
    plan = read(LOCK)
    require(digest(plan) == digest(manifest(plan["lengths"])), "changed manifest")
    return plan


def measure(a):
    require(not a.output.exists(), "fresh output required")
    plan = verified()
    agent = SpeakerAgent(Origin.CUSTOMER)
    stamp = sha(LOCK)
    path = a.journal or a.output.with_suffix(".partial")
    path.parent.mkdir(exist_ok=True, parents=True)
    records, interruptions, runs = resume(path, stamp)
    require(set(records) <= set(plan["lengths"]), "unexpected journal")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, binary),
        path.open("a", encoding="utf8") as stream,
    ):
        require(binary == read(BINARY)["head"], "deployment head")
        for name, rows in groups().items():
            for r in rows:
                if r.key not in records:
                    entry = dict(plan=stamp, key=r.key, run=run, runtime=enc.stats)
                    records[r.key] = measured(enc, agent, r, plan["lengths"][r.key], stream, entry)
                    runs[run] = enc.stats
            print(name, len(rows), sum(records[r.key]["calls"] for r in rows), flush=True)
    require(set(records) == set(plan["lengths"]), "trial coverage")
    compress(a.output, dict(plan=stamp, runs=runs, interruptions=interruptions, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("action", choices=("freeze", "measure", "check"))
    p.add_argument("--output", type=Path, default=TRIAL)
    p.add_argument("--journal", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.base)
    elif a.action == "measure":
        measure(a)
    else:
        print(verified()["groups"])
