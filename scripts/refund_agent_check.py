"""Cross-check CPU reruns, replay every dialogue and validate the observed withdrawal races."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from llmguard.serde import parse
from scripts.refund_agent_dialogues import DIALOGUES, generate
from scripts.refund_agent_eval import ARMS, RESULT, summarize, verify
from scripts.refund_agent_isolation import compare as compare_isolated
from scripts.refund_agent_race import verify as verify_races
from scripts.refund_eval import read

REPEAT = Path("evidence/refund-agent-repeat.json.gz")


def compare(first, second):
    if first["lock"] != second["lock"]:
        raise ValueError("different trial locks")
    counts = {}
    for arm in ARMS:
        a, b = first["live"][arm], second["live"][arm]
        if a.keys() != b.keys():
            raise ValueError("missing repeated prediction")
        for key, trace in a.items():
            for field in set(trace) | set(b[key]):
                if field == "ms":
                    continue
                if field not in trace or field not in b[key] or trace[field] != b[key][field]:
                    raise ValueError(f"repeated {arm} {key} differs in {field}")
        counts[arm] = len(a)
    return counts


def collect(source, target):
    verify(output=source)
    second = read(source)
    compare(read(RESULT), second)
    with target.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(second, separators=(",", ":"), allow_nan=False).encode(), mtime=0
            )
        )


def check(archive=REPEAT):
    report = verify()
    repeat = parse(gzip.decompress(archive.read_bytes()).decode())
    if summarize(repeat) != repeat["summary"]:
        raise ValueError("repeat summary mismatch")
    counts = compare(read(RESULT), repeat)
    dialogues = parse(DIALOGUES.read_text(encoding="utf8"))
    if json.dumps(dialogues, sort_keys=True) != json.dumps(generate(), sort_keys=True):
        raise ValueError("changed dialogue or audit")
    return dict(
        repeated=counts,
        gate=report["gate"],
        dialogues=dialogues["summary"],
        overlap_ms=verify_races(),
        isolated=compare_isolated(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--archive", type=Path, default=REPEAT)
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.archive)
    print("Verified", check(args.archive))
