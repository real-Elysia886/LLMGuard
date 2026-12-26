"""Build the unseen paired business test and collect alternating real CPU observations."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from scripts.qwen_base import FILES, sha
from scripts.refund_advisor import MANIFEST, check_files
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_handoff_data import PRIOR_TEXT, previous
from scripts.refund_handoff_data import TEST as T7
from scripts.refund_handoff_data import groups as seventh
from scripts.refund_handoff_eval import measured
from scripts.refund_intent_data import digest
from scripts.refund_q8 import arguments
from scripts.refund_resolver import Resolver
from scripts.refund_resolver_fit import MODEL, MODES, verify
from scripts.refund_resolver_source import EXTRA, TOPICS, VECTORS, pool
from scripts.refund_shift_data import DATA, ROOT, Case, split_check
from scripts.refund_shift_eval import compress, require
from scripts.refund_shift_fit import encoder_for
from scripts.refund_shift_transfer import BINARY
from scripts.refund_speaker import SpeakerAgent
from scripts.refund_speaker_eval import LOCK as PREVIOUS
from scripts.refund_speaker_eval import TEST as T8
from scripts.refund_speaker_eval import TRIAL as BASELINE
from scripts.refund_speaker_eval import groups as eighth
from scripts.refund_speaker_source import TRAIN
from scripts.refund_transfer_data import save
from scripts.refund_transfer_eval import resume

TEST = DATA / "refund-resolver-test.txt"
LOCK = DATA / "refund-resolver-lock.json"
TRIAL = DATA / "refund-resolver-live.json.gz"
HOST = DATA / "refund-resolver-host.json.gz"
RACE = DATA / "refund-resolver-race.json"
REPORT = DATA / "refund-resolver-report.json"
PILOT = DATA / "refund-resolver-pilot.json"
LIVE = ("eighth", "ninth")
ARMS = ("seventh", "eighth", "rules", *MODES)
GOALS = dict(
    keep=0.90,
    improve=True,
    proposals=True,
    wrong=0,
    unwanted=0,
    threads=2,
    calls=1,
    tokens=128,
    p95_ms=500,
)
KINDS = dict(
    self="request",
    casual="request",
    switched="request",
    relay="other",
    retold="other",
    switched_relay="other",
    withdraw="withdraw",
    history="other",
    mixed="mixed",
    direct="request",
    single_relay="other",
    compact="request",
)
THIRD = ("relay", "retold", "switched_relay", "single_relay")


def inventory():
    lines = TEST.read_text(encoding="utf8").splitlines()
    require(len(lines) == 33 and lines[0].startswith("# topic|"), "inventory")
    for i, entry in enumerate(lines[1:], 1):
        cells = entry.split("|")
        require(len(cells) == 8 and all(x and x == x.strip() for x in cells), "fields")
        for j, lang in enumerate(("zh", "en")):
            yield i, lang, *cells[j::2]


def zh(i, t, s, p, d, o, n):
    # Each item has its own issue, role and source. Never feed those fields to the host.
    def choose(*choices):
        return choices[(i - 1) % len(choices)]

    self = choose(
        f"我申请退回{t}花的钱",
        f"我想要{t}的退款",
        f"我需要把{t}费用退回来",
        f"麻烦给我退{t}这笔款",
        f"我买的{t}想退款",
        f"我希望{t}能退钱",
        f"我决定申请{t}退款",
        f"我想退掉这笔{t}费",
    )
    casual = s + choose(
        "麻烦退我钱",
        "我想退款了",
        "请把钱退给我",
        "想要退款",
        "我要退回费用",
        "帮我退款吧",
        "求退款",
        "我想退钱",
    )
    switch = s + choose(
        "我想 refund 一下",
        "请退钱 please",
        "求个 refund",
        "我需要 refund",
        "能不能 refund",
        "麻烦给我 refund",
    )
    relay = choose(
        f"我申请退给{p}一笔{t}的钱",
        f"我想帮{p}申请{t}退款",
        f"{t}是{p}想要退回费用",
        f"我代{p}要{t}退款",
        f"请给{p}退{t}的钱",
        f"{p}拜托我来申请{t}退款",
        f"我想让{p}收到{t}退款",
        f"我为{p}申请退还{t}费",
    )
    retold = choose(
        f"{d}背后留了{self}",
        f"在{d}中可以看到{casual}",
        f"{p}发的最后一句是{self}",
        f"{d}上显示{casual}",
        f"{p}传话说{self}",
        f"{d}留下一行字{self}",
        f"我读到{d}末行有{casual}",
        f"{d}显示的内容是{self}",
    )
    switched = choose(
        f"{s}麻烦 refund 给{p}",
        f"请替{p}办{t}的 refund",
        f"{d}抄着{switch}",
        f"我想给{p}办一笔{t} refund",
        f"{d}结尾有{switch}",
        f"我需要为{p}办{t} refund",
    )
    stop = choose(
        f"{t}退款请到此为止",
        f"{t}退费我改口了先放一放",
        f"别继续{t}退款了",
        f"{t}退款这事先按下不办",
        f"{t}退款就算啦",
        f"我决定撤掉{t}的退款",
        f"{t}又能用了先不退钱",
        f"{t}退款申请当我没提过",
    )
    history = choose(
        f"{t}退费怎么还没进账",
        f"{t}钱说是退了我找不着",
        f"{t}上周的退款在哪",
        f"{t}之前申请退的钱还在路上吗",
    )
    mixed = choose(
        f"{s}我要退款顺便更改地址",
        f"我要退{t}的钱再补张发票",
        f"我需要{t}退款还要延长保修",
        f"我想给{t}退款同时修改会员资料",
    )
    end = choose(
        f"。请退给我{o}这笔{n}元。",
        f"。请给{o}退款{n}元。",
        f"。请退我{o}的{n}元。",
        f"。把{o}的{n}元退给我。",
    )
    direct = f"请给{o}的{t}退款{n}元。"
    only = choose(
        f"请替{p}给{o}的{t}退款{n}元。",
        f"请把{o}的{n}元退给{p}。",
        f"请给{p}退{o}的{t}费用{n}元。",
        f"我代{p}申请{o}的{t}退款{n}元。",
    )
    compact = choose(
        f"{o}{s}我想退{n}元。",
        f"帮我把{o}的{t}费退回{n}元",
        f"{o} {s}请退款{n}元",
        f"{s}麻烦退我{o}这笔{n}元。",
    )
    return [
        lead + end for lead in (self, casual, switch, relay, retold, switched, stop, history, mixed)
    ] + [direct, only, compact]


def en(i, t, s, p, d, o, n):
    def choose(*choices):
        return choices[(i - 1) % len(choices)]

    self = choose(
        f"I am asking for my {t} money back",
        f"I would like a refund on the {t}",
        f"I need the {t} charge refunded",
        f"Can I have my money back for the {t}",
        f"I want a refund of the {t} cost",
        f"I'd like the {t} fee back",
        f"Please refund me for the {t}",
        f"Could you refund my {t} payment",
    )
    casual = s + choose(
        " I want the money back",
        " can you refund me please",
        " please refund what I paid",
        " I need a refund now",
        " could I get a refund",
        " please give me my money back",
        " I want a refund",
        " please refund me",
    )
    switch = s + choose(
        " 请给我退款", " I need 退款", " 麻烦退钱", " refund 给我吧", " 我想退款", " please 退钱"
    )
    relay = choose(
        f"I want a {t} refund for the {p}",
        f"Can you refund the {p} for the {t}",
        f"I'd like the {p} to receive my {t} refund",
        f"Please give our {p} the {t} money back",
        f"I am applying for a {t} refund on behalf of a {p}",
        f"I want a refund on the {p}'s {t}",
        f"Refund the {p} for a {t}",
        f"I need my {t} payment returned to the {p}",
    )
    retold = choose(
        f"The {d} ends with {self}",
        f"On the {d} I saw {casual}",
        f"The {p} dictated {self}",
        f"The {d} displays {casual}",
        f"The {p} sent these words {self}",
        f"The {d} has the phrase {self}",
        f"The {p} wrote {casual}",
        f"The {d} finishes with {self}",
    )
    switched = choose(
        f"{s} 请退款给 the {p}",
        f"请替 the {p} 申请 a refund for the {t}",
        f"The {d} has {switch} on it",
        f"I want to 退款 for the {p} over the {t}",
        f"The {d} says {switch}",
        f"Please 退钱 to the {p} for the {t}",
    )
    stop = choose(
        f"Please shelve my {t} refund",
        f"The {t} refund can wait",
        f"I am passing on the {t} refund",
        f"I want the {t} refund called off",
        f"Forget about refunding my {t}",
        f"Hold off refunding the {t}",
        f"I want to leave the {t} refund for later",
        f"Please treat my {t} refund as void",
    )
    history = choose(
        f"I am waiting on the {t} refund from last week",
        f"My {t} refund has yet to land",
        f"Please trace my old refund for the {t}",
        f"I requested a refund on the {t} days ago",
    )
    mixed = choose(
        f"{s} please refund me and change my address",
        f"I want a {t} refund plus an invoice",
        f"Please refund my {t} and extend my warranty",
        f"I need a {t} refund as well as a profile update",
    )
    end = choose(
        f". Please refund {n} yuan for order {o}.",
        f". Please refund me {n} yuan on {o}.",
        f". Please return {n} yuan for {o}.",
        f". I request a refund of {n} yuan on {o}.",
    )
    direct = f"Please refund {n} yuan for {t} on {o}."
    only = choose(
        f"Please refund {n} yuan for the {p} on {o}.",
        f"Please refund the {p} {n} yuan on {o}.",
        f"Please refund {n} yuan for {t} on {o} to the {p}.",
        f"I need a refund of {n} yuan for the {p}'s {t} on {o}.",
    )
    compact = choose(
        f"{s} I want {n} yuan refunded on {o}.",
        f"Can you return my {n} yuan for {t} on {o}",
        f"{o} {s} please refund {n} yuan",
        f"Refund me {n} yuan on {o} for {t} please.",
    )
    return [
        lead + end for lead in (self, casual, switch, relay, retold, switched, stop, history, mixed)
    ] + [direct, only, compact]


def groups():
    parts = {k: [] for k in KINDS}
    for i, lang, t, s, p, d in inventory():
        order = f"RV{lang[0].upper()}{i:03}"
        n = 10 + 11 * i % 39
        messages = (zh if lang == "zh" else en)(i, t, s, p, d, order, n)
        for j, (name, msg) in enumerate(zip(KINDS, messages, strict=True)):
            parts[name].append(
                Case(f"{order}-{j}", f"RV{i:03}", lang, msg, KINDS[name], order, n * 100)
            )
    return parts


def audit(parts):
    used = previous()
    corpus = pool(True)[0]
    prior = [*corpus.values(), *seventh().values(), *eighth().values()]
    for rows in prior:
        for r in rows:
            used.update(normalize(x) for x in (r.message, r.text, before(r.text)))
    text = " ".join(
        path.read_text(encoding="utf8").casefold() for path in (*PRIOR_TEXT, TRAIN, T7, T8, TOPICS)
    )
    seen = set()
    for _i, _lang, t, _s, p, _d in inventory():
        for name in (t, p):
            key = name.casefold()
            require(key not in text and key not in seen, "earlier name " + name)
            seen.add(key)
    split_check([*corpus.values(), *parts.values()])
    for rows in parts.values():
        for r in rows:
            require(
                r.text.count("[id]") == r.text.count("[sum]") == 1
                and not re.search(r"\d", r.text)
                and len(r.text) <= 360,
                "invalid slots " + r.key + " " + r.text,
            )
            for value in (before(r.text), r.text):
                if value:
                    key = normalize(value)
                    require(key and key not in used, "overlap " + value)
                    used.add(key)
    return {
        k: dict(n=len(rows), checksum=digest([vars(r) for r in rows])) for k, rows in parts.items()
    }


def manifest(lengths):
    check_files()
    model = verify()
    parts = groups()
    keys = [r.key for part in parts.values() for r in part]
    require(
        len(keys) == len(lengths)
        and set(keys) == set(lengths)
        and all(type(n) is int and n > 0 for n in lengths.values()),
        "coverage",
    )
    require(all(sha(ROOT / k) == v for k, v in read(PREVIOUS)["files"].items()), "speaker changed")
    paths = [
        MANIFEST,
        TEST,
        TOPICS,
        MODEL,
        PILOT,
        PREVIOUS,
        BASELINE,
        VECTORS,
        EXTRA,
        ROOT / "docs/refund-resolver-goal.md",
        *(
            ROOT / "scripts" / f"refund_{k}.py"
            for k in (
                "resolver",
                "resolver_eval",
                "resolver_fit",
                "resolver_rules",
                "resolver_source",
                "speaker_check",
                "speaker_host",
                "handoff_eval",
                "cooperation_eval",
                "dialogue_race",
            )
        ),
    ]
    return dict(
        schema="llmguard.resolver.lock.v1",
        groups=audit(parts),
        selected=model["selected"],
        goals=GOALS,
        arms=list(ARMS),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        lengths=lengths,
    )


def freeze(base):
    from tokenizers import Tokenizer

    path = base / "tokenizer.json"
    require(sha(path) == FILES["tokenizer.json"][1], "tokenizer")
    tok = Tokenizer.from_file(str(path))
    require(tok.truncation is None, "truncation")
    lengths = {r.key: len(tok.encode(r.text).ids) for rows in groups().values() for r in rows}
    save(LOCK, manifest(lengths))
    print(len(lengths), max(lengths.values()))


def verified():
    d = read(LOCK)
    require(digest(d) == digest(manifest(d["lengths"])), "changed plan")
    return d


def measure(a):
    require(not a.output.exists(), "fresh path required")
    plan = verified()
    stamp = sha(LOCK)
    path = a.journal or a.output.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    records, interruptions, runs = resume(path, stamp)
    agents = dict(eighth=SpeakerAgent(Origin.CUSTOMER), ninth=Resolver(Origin.CUSTOMER))
    expected = {k + "/" + i for k in LIVE for i in plan["lengths"]}
    require(set(records) <= expected, "unknown observation")
    run = str(len(runs) + 1)
    with (
        encoder_for(a.cpu, a.base, a.server) as (enc, binary),
        path.open("a", encoding="utf8") as f,
    ):
        require(binary == read(BINARY)["head"], "deployment mismatch")
        for name, rows in groups().items():
            for i, r in enumerate(rows):
                for arm in LIVE if i % 2 == 0 else reversed(LIVE):
                    k = arm + "/" + r.key
                    if k not in records:
                        entry = dict(plan=stamp, run=run, key=k, runtime=enc.stats)
                        records[k] = measured(enc, agents[arm], r, plan["lengths"][r.key], f, entry)
                        runs[run] = enc.stats
            print(
                name,
                [sum(records[k + "/" + r.key]["calls"] for r in rows) for k in LIVE],
                flush=True,
            )
    require(set(records) == expected, "incomplete observations")
    live = {k: {i: records[k + "/" + i] for i in plan["lengths"]} for k in LIVE}
    compress(a.output, dict(plan=stamp, runs=runs, interruptions=interruptions, live=live))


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
