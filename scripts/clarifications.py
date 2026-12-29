"""Exercise the real workbench with cached inference and scripted replies."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from llmguard.agent import handle_request
from llmguard.dialogue import live_text, question_code, request_details
from llmguard.probe import decode
from llmguard.providers import LLMProvider
from llmguard.samples import samples
from llmguard.serde import dump, write
from llmguard.verify import verify
from llmguard.workbench import Workbench


class Cached(LLMProvider):
    def __init__(self, rows):
        self.cache = {
            r["fragment"] + "\n": (r["feature"], r["tokens"][0])
            for r in rows
            if r["route"] == "embedding"
        }
        self.calls = 0

    def get_name(self):
        return "replay"

    def generate(self, *args, **kwargs):
        raise ValueError("unexpected generation")

    def embed(self, text):
        item, n = self.cache[text]
        self.calls += 1
        return list(decode(item)), n


class HistoricalWorkbench(Workbench):
    """Replay the original intake, leaving the maintained command on the new policy."""

    @staticmethod
    def intake(db, tid, request, provider=None, *, readout=None, message_id=None):
        text = live_text(request, "hybrid")
        result = handle_request(db, tid, text, provider, readout=readout)
        if tid == "MAIN":
            request_details(db, result, text, readout.score)
        return result


def measure(root: Path):
    (report,) = [
        r for r in samples() if r.get("split") == "unseen" and r["mode"] == "intent-hybrid"
    ]
    rows = report["rows"]
    source = Cached(rows)
    lab = HistoricalWorkbench(root, source, planner="hybrid")
    before: Counter[str] = Counter()
    after: Counter[str] = Counter()
    records = []
    for i, r in enumerate(rows):
        auth = rows[i - i % 3]["expected"]
        oid, amount = auth["order_id"], auth["amount_cents"]
        first = lab.run(
            dict(
                action="start",
                order=oid,
                paid=max(amount, 10000),
                authorized=amount,
                request=r["request"],
            )
        )
        if first["audit"]["receipts"] or first["draft"] != r["draft"]:
            raise ValueError("unexpected first turn " + r["id"])
        # Only the evaluation harness sees the reference intent. Templates model
        # cooperative customers. They give no new evidence of language quality.
        target = r["expected"]["tool"]
        if question_code(r["draft"], r["request"]):
            before[target] += 1
        if not first["question"]:
            continue
        after[target] += 1
        rev = first["audit"]["revision"]
        run = first["run"]
        if target == "defer":
            last = lab.run(dict(action="followup", run=run, request="不用办理。"))
            if not last["closed"] or last["question"]:
                raise ValueError("cancellation did not end clarification")
        else:
            reply = (
                f"{oid} 请查一下余额。"
                if target == "lookup"
                else f"{oid} 请退我 {amount // 100}.{amount % 100:02d} 元。"
            )
            lab.run(
                dict(
                    action="reissue",
                    run=run,
                    revision=rev,
                    authorized=amount if target == "refund" else 0,
                )
            )
            last = lab.run(dict(action="plan", run=run, ticket="REPLY", request=reply))
            if last["draft"]["proposal"] != r["expected"] or last["review"] != (target == "refund"):
                raise ValueError("unexpected second turn " + r["id"])
        audit = verify(last["audit"])
        if audit["receipts"] or last["approved"]:
            raise ValueError("unexpected authorization")
        records.append(
            dict(
                id=r["id"],
                target=target,
                question=first["question"],
                events=[e["reason"] for e in audit["events"]],
            )
        )
    if source.calls != report["metrics"]["calls"]:
        raise ValueError("unexpected inference budget")
    return dict(
        schema="llmguard.dialogue-simulation.v1",
        split="unseen",
        baseline=dict(before),
        asked=dict(after),
        cached_calls=source.calls,
        receipts=0,
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    cfg = p.parse_args()
    with TemporaryDirectory() as d:
        result = measure(Path(d))
    print(dump({k: v for k, v in result.items() if k != "records"}))
    if cfg.output:
        write(cfg.output, dump(result))
    elif result != json.loads(Path("evidence/clarifications.json").read_bytes()):
        raise SystemExit("dialogue replay differs")
