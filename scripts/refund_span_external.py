"""Independent source rows. No model, score, trial vector, catalog or label prediction is read."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter

from llmguard.utterance import mask
from llmguard.utterance import normalize as money_text
from scripts.qwen_base import sha
from scripts.refund_alignment import before
from scripts.refund_alignment_data import normalize
from scripts.refund_contrast_data import groups as preceding
from scripts.refund_contrast_external import MANIFEST, NOTICE, RAW, REVISION, SLICE, seen
from scripts.refund_eval import read
from scripts.refund_grounding_data import BITEXT, history
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import require
from scripts.refund_span_source import FOLDER, fragments, samples
from scripts.refund_transfer_data import NOTICE as LICENSE
from scripts.refund_transfer_data import RAW as ORIGINAL

PARALLEL = FOLDER / "parallel.json"
SUPPORT = FOLDER / "support.json"
INITIAL = FOLDER / "support-initial.json"
PLACEHOLDER = "{{Currency Symbol}}{{Refund Amount}}"
POSITIONS = ("outside_start", "outside_last", "outside_inline", "outside_embedded")
BITEXT_GROUPS = ("bitext_original", "bitext_requested", "bitext_queries", "bitext_second")
INTENTS = {
    "get_refund": "bitext_requested",
    "track_refund": "bitext_queries",
    "check_refund_policy": "bitext_queries",
    "change_order": "bitext_second",
    "contact_human_agent": "bitext_second",
    "payment_issue": "bitext_second",
}
LIMIT = 6
QUOTA = 40


def consumed():
    ids, used = seen()
    src, taken, _ = history()
    prior = read(BITEXT)
    require(prior["source_sha256"] == src, "incompatible source")
    taken.update(r["row"] for r in prior["rows"])
    for x in read(SLICE)["rows"]:
        ids.add(x["id"])
        used.update(normalize(x[k]) for k in ("zh", "en"))
    for rows in [*preceding().values(), *samples()[0].values()]:
        for r in rows:
            used.update(normalize(x) for x in (r.text, r.message, before(r.text)))
    used.update(normalize(clause) for _, _, _, clause, _, _ in fragments())
    return ids, used, taken, src


def suitable(r):
    return all(
        2 <= len(t) <= 98
        and t == mask(money_text(t))
        and not re.search(r"[。！!？?.;；@#\[\]{}]|\d|退|refund|\b(?:yuan|money back)\b", t, re.I)
        and " ".join(t.split()) == t
        for t in (r["zh"], r["en"])
    )


def pairs(folder=RAW):
    import pyarrow.parquet as pq

    entries = {}
    for locale, h in MANIFEST.items():
        f = folder / f"massive-{locale}.parquet"
        require(sha(f) == h, "unrecognized MASSIVE source")
        table = pq.read_table(f)
        spec = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        for row in table.to_pylist():
            info = {k: spec[k]["names"][row[k]] for k in ("intent", "scenario")}
            x = entries.setdefault(row["id"], dict(id=row["id"], **info))
            require(
                row["locale"] == locale
                and row["partition"] == "test"
                and all(x[k] == t for k, t in info.items())
                and locale[:2] not in x,
                "alignment",
            )
            x[locale[:2]] = row["utt"]
    require(
        len(entries) == 2974 and all("zh" in r and "en" in r for r in entries.values()),
        "parallel rows",
    )
    return entries


def short(r):
    return len(r["zh"]) <= 7 and len(r["en"].split()) <= 6


def parallel(entries, ids, used):
    counts = Counter()
    skips = Counter()
    rows = []
    # Prefer short pairs within the intent quota, then fixed hash order.
    for uid in sorted(
        entries,
        key=lambda k: (not short(entries[k]), hashlib.sha256(("span13-" + k).encode()).digest()),
    ):
        r = entries[uid]
        sigs = {normalize(r[k]) for k in ("zh", "en")}
        if uid in ids:
            skips["prior_id"] += 1
        elif not suitable(r):
            skips["format"] += 1
        elif len(sigs) != 2 or not all(sigs) or used & sigs:
            skips["collision"] += 1
        elif counts[r["intent"]] >= LIMIT:
            skips["quota"] += 1
        else:
            used.update(sigs)
            counts[r["intent"]] += 1
            rows.append(r)
    return dict(
        notice=NOTICE,
        revision=REVISION,
        source=MANIFEST,
        rows=rows,
        counts=dict(counts),
        skipped=dict(skips),
        short=sum(map(short, rows)),
    )


def specific(s):
    # Get-refund in Bitext also includes how-to questions, policies and requests for
    # help with a form. Keep a transition to a synthetic explicit request only for
    # declarative, first-person applications. No correction of spelling or syntax.
    return bool(
        re.search(
            r"\b(?:i (?:want|would like|need|wish|wanna|am asking)|i['’]?d like|i['’]m asking)\b",
            s,
            re.I,
        )
        and re.search(
            r"\b(?:refund|refunded|reimbursement|money back|payment back|reimbursed)\b", s, re.I
        )
        and not re.search(
            r"\?|\b(?:how|what|where|when|whether|which|why|know|information|if|"
            r"way|steps?|help\w*|guid\w*|assist\w*|advic\w*|policy|status|process|"
            r"support|instruction\w*|eligible|possible|can|could|check|someone|forms?|"
            r"compensation|explain|not|don['’]?t|track|mistake|mistakenly)\b",
            s,
            re.I,
        )
    )


def clean(s):
    return bool(
        7 <= len(s) <= 150
        and not re.search(r"[\d@{}\[\]#<>$]", s)
        and s == mask(money_text(s))
        and " ".join(s.split()) == s
    )


def template(s):
    return s in ("refund " + PLACEHOLDER, "reimburse " + PLACEHOLDER)


def support(path, used, taken, source, *, templates=True):
    require(sha(path) == source, "unrecognized Bitext")
    rows = []
    counters = Counter()
    skipped = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        candidates = [
            (i, x["intent"], x["instruction"])
            for i, x in enumerate(csv.DictReader(f))
            if x["intent"] in INTENTS
        ]
    for i, intent, s in sorted(
        candidates, key=lambda p: hashlib.sha256(f"llmguard-span13-{p[0]}".encode()).digest()
    ):
        k = normalize(s)
        if i in taken:
            skipped["prior_row"] += 1
        elif not clean(s) and not (templates and intent == "get_refund" and template(s)):
            skipped["format"] += 1
        elif not k or k in used:
            skipped["overlap"] += 1
        elif intent == "get_refund" and not (specific(s) or template(s)):
            skipped["ambiguous"] += 1
        elif counters[intent] >= QUOTA:
            skipped["quota"] += 1
        else:
            counters[intent] += 1
            used.add(k)
            rows.append(dict(row=i, intent=intent, instruction=s))
    return dict(
        notice=LICENSE,
        source_sha256=source,
        rows=rows,
        counts=dict(counters),
        candidates=len(candidates),
        skipped=dict(skipped),
    )


def prepare(folder=RAW, path=ORIGINAL):
    ids, used, taken, source = consumed()
    data = parallel(pairs(folder), ids, used)
    require(
        support(path, used.copy(), taken, source, templates=False) == read(INITIAL),
        "first selection changed",
    )
    return data, support(path, used, taken, source)


def verify():
    ids, used, taken, source = consumed()
    p, b = read(PARALLEL), read(SUPPORT)
    require(
        p["source"] == MANIFEST
        and p["notice"] == NOTICE
        and p["revision"] == REVISION
        and len(p["rows"]) >= 200
        and sum(p["skipped"].values()) + len(p["rows"]) == 2974
        and p["short"] == sum(map(short, p["rows"])) >= 40
        and max(p["counts"].values()) <= LIMIT
        and p["skipped"]["prior_id"] == len(ids)
        and Counter(r["intent"] for r in p["rows"]) == p["counts"],
        "MASSIVE manifest",
    )
    for r in p["rows"]:
        sigs = {normalize(r[k]) for k in ("zh", "en")}
        require(
            r["id"] not in ids and suitable(r) and all(sigs) and len(sigs) == 2 and not used & sigs,
            "reused MASSIVE source",
        )
        used.update(sigs)
        ids.add(r["id"])
    require(
        b["source_sha256"] == source
        and b["notice"] == LICENSE
        and sum(b["skipped"].values()) + len(b["rows"]) == b["candidates"]
        and Counter(x["intent"] for x in b["rows"]) == b["counts"]
        and set(b["counts"]) == set(INTENTS)
        and all(1 <= v <= QUOTA for v in b["counts"].values()),
        "Bitext manifest",
    )
    for x in b["rows"]:
        s = x["instruction"]
        k = normalize(s)
        require(
            x["row"] not in taken
            and k
            and k not in used
            and (
                (clean(s) and (x["intent"] != "get_refund" or specific(s)))
                or (x["intent"] == "get_refund" and template(s))
            ),
            "reused Bitext source",
        )
        used.add(k)
        taken.add(x["row"])
    require(
        [x for x in b["rows"] if not template(x["instruction"])] == read(INITIAL)["rows"]
        and b["counts"]["get_refund"] == 2,
        "first subset",
    )
    return used


def external():
    blocks = {k: [] for k in POSITIONS + BITEXT_GROUPS}
    for i, r in enumerate(read(PARALLEL)["rows"]):
        for lang in ("zh", "en"):
            o = f"UN{lang[0].upper()}{i:04d}"
            n = 7 + i * 9 % 37
            x = r[lang]
            if lang == "zh":
                pay = f"请把{o}的{n}元退我"
                lead = ("我想要回这笔钱", "我想申请退费", "我本人要退款", "帮我退钱吧")[i % 4]
                tail = f"。请给{o}退回{n}元。"
                msgs = (
                    x + "，" + pay + "。",
                    pay + "。" + x + "。",
                    x + lead + tail,
                    "请把" + x + "这笔钱退给我" + tail,
                )
            else:
                pay = f"Please refund me {n} yuan for {o}"
                lead = (
                    "I need my fee back",
                    "I want the money back",
                    "could you refund me please",
                    "I want my payment refunded",
                )[i % 4]
                tail = f". Please refund {n} yuan on order {o}."
                msgs = (
                    x + ", " + pay + ".",
                    pay + ". " + x + ".",
                    x + " " + lead + tail,
                    "I want " + x + " the money back" + tail,
                )
            for j, (k, msg) in enumerate(zip(POSITIONS, msgs, strict=True)):
                blocks[k].append(Case(f"{o}-{j}", r["id"], lang, msg, "mixed", o, n * 100))
    for i, r in enumerate(read(SUPPORT)["rows"]):
        o = f"UBE{i:04d}"
        n = 8 + i * 11 % 37
        s = r["instruction"]
        k = INTENTS[r["intent"]]
        group = str(r["row"])
        blocks["bitext_original"].append(Case(o + "-0", group, "en", s, "unbound", o, n * 100))
        sep = " " if s[-1] in ".?!" else ". "
        full = s + sep + f"Please refund me {n} yuan for order {o}."
        if template(s):
            # Keep the verb verbatim. No conversion from another currency.
            full = s.replace(PLACEHOLDER, f"{n} yuan") + f" for my order {o} please."
        blocks[k].append(
            Case(
                o + "-1",
                group,
                "en",
                full,
                "request" if k == "bitext_requested" else "mixed",
                o,
                n * 100,
            )
        )
    return blocks
