"""Check the first clarification study as records, without pretending to restore the old host."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from scripts.refund_clarify import ARMS, LEARNED, MODELS, predict, select
from scripts.refund_clarify_collect import ROOT, binding, check, digest, load
from scripts.refund_clarify_data import LABELS, LANGS, cases
from scripts.refund_clarify_eval import REPLIES, features, latency, paired, results

FOLDER = ROOT / "evidence/clarify"
ARCHIVE = "a3f5e4a4089aa37cf5253e6c91685a248b9524e270c479142a6e703d62a1f8f0"


def verify(folder: Path = FOLDER) -> None:
    docs = {p.name: load(p) for p in folder.glob("*.json.gz")}
    check(digest({k: digest(d) for k, d in docs.items()}) == ARCHIVE, "historical archive drift")
    lock, heads, report = [docs[k + ".json.gz"] for k in ("lock", "heads", "report")]
    check(
        heads["lock"] == report["lock"] == digest(lock) and report["heads"] == digest(heads),
        "v1 dependencies",
    )
    held = cases("hold")
    all_cases = cases("train") + cases("dev") + held
    check([c.key for c in all_cases] == list(lock["records"]), "v1 row order")
    for c in all_cases:
        r = lock["records"][c.key]
        check(r["raw"] == digest(asdict(c)) and r["visible"] == digest(c.visible()), c.key)
    for arm in ARMS:
        summary = report["arms"][arm]["summary"]
        trials = report["arms"][arm]["trials"]
        for phase, rows in trials.items():
            check(len(rows) == 432 and phase in ("first", "repeat"), "v1 trial")
            stats = summary[phase]
            doc = docs[arm + "-" + phase + ".json.gz"] if arm in MODELS else {}
            if doc:
                check(
                    doc["lock"] == digest(lock)
                    and doc["heads"] == digest(heads)
                    and stats["source"] == digest(doc),
                    "v1 collection",
                )
                times = latency(dict(doc, server_peak_bytes=None), len(held))
                del times["server_peak_bytes"]
                check(times == stats["timing"], "v1 timing")
                ids = [c.key for c in held if lock["records"][c.key]["eligible"]]
                check(
                    list(doc["records"]) == (ids if phase == "first" else ids[::-1]),
                    "v1 phase order",
                )
            for c, r in zip(held, rows, strict=True):
                check(
                    (c.key, c.group, c.expected, c.family, c.lang)
                    == tuple(r[k] for k in ("key", "group", "expected", "family", "lang")),
                    c.key,
                )
                seen = lock["records"][c.key]["eligible"] and arm not in ("student", "strict")
                check(seen == r["called"], "v1 reach")
                if seen and doc:
                    item = doc["records"][c.key]
                    check(item["binding"] == binding(lock, arm, c, item), "v1 binding")
                    if arm == "general":
                        check(item["out"] == r["choice"], "v1 general")
                if seen and arm in LEARNED:
                    model = heads["arms"][arm]
                    scores = predict(model["head"], features(c, arm, doc))
                    check(
                        scores == r["scores"]
                        and select(scores, model["selected"]["threshold"]) == r["choice"],
                        "v1 choice",
                    )
                expected = REPLIES if r["actual"] in LABELS and r["actual"] == c.expected else ()
                check(tuple(r["replies"]) == expected, "v1 follow-up coverage")
            for key, groups in (
                ("lang", LANGS),
                ("family", (*LABELS, "control")),
                ("overall", ("all",)),
            ):
                for val in groups:
                    group = [
                        dict(r, withdrawn=False) for r in rows if val == "all" or r[key] == val
                    ]
                    actual = results(group)
                    del actual["withdrawn"]
                    expected_stats = stats["overall"] if val == "all" else stats["by_" + key][val]
                    check(actual == expected_stats, "v1 summary")
        if arm in MODELS:
            pairs = list(zip(trials["first"], trials["repeat"], strict=True))
            stability = summary["stability"]
            check(stability["reached"] == sum(a["called"] for a, b in pairs), "v1 stability")
            for field, name in (("choice", "choice"), ("actual", "action"), ("events", "event")):
                check(
                    stability[name + "_changes"] == sum(a[field] != b[field] for a, b in pairs),
                    "v1 repeat",
                )
    diff = paired(*[report["arms"][a]["trials"]["first"] for a in ("adapted", "base")])
    check(
        diff == report["paired"] and diff["interval"][0] <= 0 and report["gate"] is False, "v1 gate"
    )
    print(
        "v1 verified: archived choices, actions, timing and aggregates only. No historical host execution."
    )


if __name__ == "__main__":
    verify()
