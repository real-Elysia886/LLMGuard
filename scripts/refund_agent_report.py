"""Build the standalone, offline Agent decision explorer from verified evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_agent_check import check
from scripts.refund_agent_data import batches
from scripts.refund_agent_dialogues import DIALOGUES
from scripts.refund_agent_eval import ARMS, MANIFEST, RESULT
from scripts.refund_agent_isolation import ISOLATION
from scripts.refund_data import ROOT
from scripts.refund_eval import read
from scripts.refund_scenarios import SPLITS
from scripts.refund_trial import LOCK

ASSETS = ROOT / "scripts/viewer"
DEFAULT = Path("output/LLMGuard-Agent.html")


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
    html = html.replace("/*DATA*/", content)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        out.write(html)
    print(path.resolve(), path.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=DEFAULT)
    build(p.parse_args().output)
