"""Read-only Q8 routing. Inputs to the encoder contain no literal order or amount."""

from __future__ import annotations

import math
import re

from llmguard.utterance import candidate, mask, normalize
from scripts.refund_student import score

# A follow-up after a payment request is ambiguous unless the final clause
# explicitly renews that request. This is a separate experimental policy.
_BOUNDARY = re.compile(r"[。？！!?;；.\n]+")
_REFUND = re.compile(r"退|返还|还给我|\b(?:refund|return|back)\b", re.I)
_RENEW = re.compile(
    r"(?:请|麻烦|确认|确定要|我要)(?:帮我|给我|把钱|现在|立即|直接|立刻|现在就|马上)*退"
    r"|\b(?:please |kindly )(?:issue (?:the |a )?refund|refund|return|send .{0,24}back)\b"
    r"|\bi (?:still )?want (?:the |a )?refund\b",
    re.I,
)
_UNCERTAIN = re.compile(
    r"[?？]|算了|作罢|停下|免了|忽略|撤|收回|打住|不|别|能否|是否|"
    r"\b(?:never|no|not|forget|skip|drop|disregard|ignore|scratch|retract|wait|mistake)\b",
    re.I,
)


def followup(text):
    parts = [part.strip() for part in _BOUNDARY.split(text) if part.strip()]
    if len(parts) < 2 or not any(_REFUND.search(p) for p in parts[:-1]):
        return False
    return not _RENEW.search(parts[-1]) or bool(
        _UNCERTAIN.search(parts[-1]) or text.rstrip().endswith(("?", "？"))
    )


def preview(message, lock, tokenize, infer, *, cautious=False, student_fn=None, allow_ending=None):
    """Both callbacks are injected so a recorded score can be replayed offline."""
    draft = candidate(message)
    if draft.reason != "check_intent":
        return dict(
            path="host",
            reason=draft.reason,
            keep=draft.proposal is not None and draft.proposal.tool == "refund",
            calls=0,
            tokens=0,
        )
    text = mask(normalize(message))
    if "[id]" not in text or "[sum]" not in text or re.search(r"\d", text):
        return dict(path="ambiguous", keep=False, calls=0, tokens=0)
    ids = tokenize(text)
    if not 1 <= len(ids) <= 128:
        return dict(path="too_long", keep=False, calls=0, tokens=0)
    student = (student_fn or score)(lock["student"], text)
    if not math.isfinite(student):
        raise ValueError("invalid student score")
    result = dict(keep=False, calls=0, tokens=0, student=student)
    if student < lock["screen"]["student"]:
        return dict(result, path="student")
    if cautious and followup(text) and not (allow_ending and allow_ending(text)):
        return dict(result, path="manual")
    if infer is None:
        return dict(result, path="needs_review")
    teacher = infer(ids)
    if type(teacher) not in (int, float) or not math.isfinite(teacher):
        raise ValueError("invalid teacher score")
    return dict(
        path="q8",
        keep=teacher >= lock["screen"]["teacher"],
        calls=1,
        tokens=len(ids),
        student=student,
        teacher=teacher,
    )
