"""One masked embedding, several small readouts, one host-controlled question at most."""

from __future__ import annotations

import math
import re

from llmguard.utterance import mask, normalize
from scripts.refund_context import _CUES
from scripts.refund_eval import read
from scripts.refund_q8 import predict
from scripts.refund_shift import CUT, Result, ShiftAgent, verify_score
from scripts.refund_shift_data import CLASSES
from scripts.refund_shift_fit import MODEL as PREVIOUS
from scripts.refund_shift_fit import Semantic
from scripts.refund_shift_transfer import MODEL

ARMS = ("v3", "previous", "policy", "augmented", "guarded")
# Existing correction and citation lexicons, plus an explicit annotation field
# observed in the first regression. No domain names or per-case exceptions.
ANNOTATION = re.compile(r"备注|附言|\b(?:memo|annotation)\b", re.I)
TOPIC = re.compile(
    r"退款|退钱|退还|返还|钱退|退回|\b(?:refund\w*|reimburs\w*|restitution\w*|"
    r"compensation\w*|rebates?|money back|paid back|(?:get|give|want).{0,24}back)\b",
    re.I,
)
BOUNDARY = re.compile(r"[。.!！?？\n；;]+")
DEFAULT = dict(request=0.80, context=0.90, mixed=0.08, withdrawal=0.10)


def context(text):
    """A second, complete request can only prompt a fresh form on same-topic evidence."""
    parts = [p.strip() for p in BOUNDARY.split(text) if p.strip()]
    topic = (
        len(parts) >= 2
        and "[id]" in parts[-1]
        and "[sum]" in parts[-1]
        and any(TOPIC.search(p) for p in parts[:-1])
    )
    return dict(
        hold=bool(ANNOTATION.search(text) or _CUES[7].search(text) or _CUES[6].search(text)),
        same_topic=bool(topic),
    )


def check(score):
    if type(score) is not dict or set(score) != {
        "binary",
        "local",
        "open",
        "augmented",
        "transfer",
    }:
        raise ValueError("unexpected transfer response")
    for name in ("open", "augmented", "transfer"):
        verify_score(dict(binary=score["binary"], local=score["local"], open=score[name]))


class Readouts:
    def __init__(self, binary, model=None):
        self.binary = binary
        self.models = {}
        for name, obj in {**read(PREVIOUS)["models"], **(model or read(MODEL))["models"]}.items():
            expected = list(CLASSES[:3] if name == "local" else CLASSES)
            if obj["classes"] != expected or len(obj["heads"]) != len(expected):
                raise ValueError("class order")
            self.models[name] = Semantic(obj)

    def __call__(self, v):
        if len(v) != 1024 or not abs(math.hypot(*v) - 1) < 1e-4:
            raise ValueError("invalid embedding")
        result = {name: fn.classify(v) for name, fn in self.models.items()}
        result["binary"] = predict(v, self.binary)
        check(result)
        return result


def decide(plan, score, head, teacher, cuts):
    if not plan["need"]:
        raise ValueError("transfer only applies to selected candidates")
    if score is None:
        return Result("review", "unavailable")
    request, withdraw, other, mixed = score[head]
    if withdraw >= 0.80 and plan["withdraw"] >= 0.50:
        return Result("stop", "withdrawal_agreement")
    if plan["hold"]:
        return Result("review", "context_conflict")
    if plan["withdraw"] >= CUT["withdraw"]:
        return Result("review", "possible_withdrawal")
    if withdraw >= cuts["withdrawal"]:
        return Result("review", "semantic_withdrawal")
    if mixed >= cuts["mixed"]:
        return Result("review", "mixed")
    if request < cuts["request"] or other >= 0.15:
        return Result("review", "uncertain")
    if plan["loose"]:
        if (
            plan["follow"]
            and plan["confirm"] >= 0.65
            and plan["priority"] >= CUT["rescue"]
            and request >= CUT["propose"]
        ):
            return Result("ask", "check_confirmation")
        if (
            plan["loose"] == "prefix"
            and plan["same_topic"]
            and request >= cuts["context"]
            and plan["priority"] >= CUT["rescue"]
        ):
            return Result("ask", "topic_check")
        return Result("review", plan["loose"])
    if (
        plan["path"] == "needs_review"
        and score["binary"] >= teacher
        and plan["priority"] >= CUT["lexical"]
        and request >= CUT["propose"]
    ):
        return Result("propose", "agreement")
    if plan["priority"] >= CUT["rescue"]:
        return Result("ask", "fresh_instruction")
    return Result("review", "uncertain")


class TransferAgent(ShiftAgent):
    """Keep the frozen prefilter, snapshot checks and single host ask of ShiftAgent."""

    def __init__(self, cuts=None):
        super().__init__()
        self.cuts = dict(DEFAULT if cuts is None else cuts)

    def plan(self, message, tokenize):
        plan, ids = super().plan(message, tokenize)
        if plan["need"]:
            plan.update(context(mask(normalize(message))))
        return plan, ids

    def results(self, plan, score):
        if score is not None:
            check(score)
        baseline = None if score is None else {k: score[k] for k in ("binary", "local", "open")}
        old = super().results(plan, baseline)
        results = dict(v3=old["v3"], previous=old["guarded"])
        for arm, head in (("policy", "open"), ("augmented", "augmented"), ("guarded", "transfer")):
            results[arm] = (
                vars(decide(plan, score, head, self.teacher, self.cuts))
                if plan["need"]
                else dict(old["guarded"])
            )
        return results

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        def safe(ids):
            score = infer(ids)
            check(score)
            return score

        return super().observe(
            db, tid, message, tokenize, safe if infer is not None else None, ask=ask
        )
