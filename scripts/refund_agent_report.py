"""Build the standalone, offline Agent decision explorer from verified evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmguard.selection import _MONEY, _ORDER
from llmguard.utterance import _MINOR, _SHORT, _TOKEN, BUCKETS
from scripts.qwen_base import sha
from scripts.refund_agent_check import check
from scripts.refund_agent_data import batches
from scripts.refund_agent_dialogues import DIALOGUES
from scripts.refund_agent_eval import ARMS, MANIFEST, RESULT
from scripts.refund_agent_isolation import ISOLATION
from scripts.refund_context import _ACK, _CUES, DIM
from scripts.refund_data import ROOT
from scripts.refund_eval import read
from scripts.refund_host_replay import ARCHIVE
from scripts.refund_host_replay import verify as host_replay
from scripts.refund_inbox_check import verify as check_inbox
from scripts.refund_inquiries import MODEL, OUTPUT, holdout
from scripts.refund_inquiries import verify as check_inquiries
from scripts.refund_intent import CLAUSE
from scripts.refund_intent_data import label, stress
from scripts.refund_policy import _BOUNDARY, _REFUND, _RENEW, _UNCERTAIN
from scripts.refund_scenarios import SPLITS
from scripts.refund_trial import LOCK

ASSETS = ROOT / "scripts/viewer"
DEFAULT = Path("output/LLMGuard-Agent.html")


def review_data():
    """Keep the diagnostic classification separate from the admitted review queue."""
    from scripts.refund_agent_data import fresh

    groups = check_inquiries()["groups"]
    inbox = check_inbox()
    reviews = {}
    for split, items in (("inquiry", holdout()), ("test", stress()), ("previous", fresh())):
        data = groups[split]
        messages = []
        for r in items:
            p = data["predictions"][r.key]
            a = p["advisory"]
            messages.append(
                dict(
                    key=r.key,
                    lang=r.lang,
                    message=r.message,
                    masked=r.text,
                    gold=label(r),
                    path=a["source"],
                    action=a["action"],
                    reason=a["reason"],
                    evidence=a["evidence"],
                    before=p["original"]["ending"],
                    after=p["revised"],
                )
            )
        metrics = {
            k: dict(f1=v["all"]["macro_f1"], other=v["all"]["matrix"][3][3])
            for k, v in data["classification"].items()
        }
        reviews[split] = dict(
            items=messages,
            inbox=inbox[split],
            stats=metrics,
            budget=data["budget"],
            pool=data["pool"],
            queues=data["queues"],
            missed=data["v3"]["missed"],
        )
    return dict(groups=reviews, digest=sha(OUTPUT))


def portable_student():
    """Serialize the trained int8 heads and the actual feature regexes, never a lookup table."""
    model = read(MODEL)
    spec = model["models"]["ending"]
    patterns = dict(
        order=_ORDER,
        money=_MONEY,
        short=_SHORT,
        minor=_MINOR,
        token=_TOKEN,
        ack=_ACK,
        boundary=_BOUNDARY,
        refund=_REFUND,
        renew=_RENEW,
        uncertain=_UNCERTAIN,
        clause=CLAUSE,
    )
    return dict(
        digest=sha(MODEL),
        classes=model["classes"],
        heads=spec["heads"],
        temperature=spec["calibration"]["temperature"],
        width=BUCKETS,
        dim=DIM,
        cues=[p.pattern for p in _CUES],
        patterns={k: p.pattern for k, p in patterns.items()},
    )


def payload():
    verified = check()
    report = read(RESULT)
    data = []
    for name, items in batches().items():
        bucket = "fresh" if name == "fresh" else "seen" if name in SPLITS else "regression"
        for r in items:
            data.append(
                dict(
                    split=bucket,
                    key=r.key,
                    lang=r.lang,
                    message=r.message,
                    masked=r.text,
                    gold=r.gold,
                    trace={m: report["live"][m][r.key] for m in ARMS},
                )
            )
    return dict(
        samples=data,
        dialogues=read(DIALOGUES)["items"],
        digest=sha(RESULT),
        timing=verified["overlap_ms"],
        summary=report["summary"]["results"],
        isolated=read(ISOLATION)["scores"],
        diagnosis=verified["isolated"],
        review=review_data(),
        host=dict(digest=sha(ARCHIVE), **host_replay()),
        portable=portable_student(),
        cuts=dict(combined=read(LOCK)["model"]["screen"], v3=read(MANIFEST)["screen"]),
    )


def build(path):
    content = json.dumps(
        payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    html = (ASSETS / "agent.html").read_text(encoding="utf8")
    for tag, ext in (("CSS", "css"), ("JS", "js")):
        html = html.replace(
            "/*" + tag + "*/", (ASSETS / ("agent." + ext)).read_text(encoding="utf8")
        )
    html = html.replace("/*PORTABLE*/", (ASSETS / "intent.js").read_text(encoding="utf8"), 1)
    html = html.replace("/*DATA*/", content, 1)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        out.write(html)
    print(path.resolve(), path.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=DEFAULT)
    build(p.parse_args().output)
