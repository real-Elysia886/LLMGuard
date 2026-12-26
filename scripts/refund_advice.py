"""Attach an optional, read-only triage note inside a host snapshot boundary."""

from __future__ import annotations

from scripts.qwen_base import sha
from scripts.refund_agent import AgentContext, snapshot
from scripts.refund_eval import read
from scripts.refund_inquiries import LOCK, MODEL, student
from scripts.refund_intent import contract


def reviewer():
    if read(LOCK)["student"] != sha(MODEL):
        raise ValueError("mismatched review classifier")
    return student()


def explain(model, message, result, screen, *, stale=False):
    context = AgentContext(result["phase"], result["follow_up"])
    return contract(model, message, context, result, screen, stale=stale)


def observe(router, model, db, tid, message, tokenize, infer, *, follow_up=False):
    """Host must still revalidate at use time. No draft, execution or durable queue here."""
    initial = snapshot(db, tid, follow_up)
    observed = router.observe(db, tid, message, tokenize, infer, follow_up=follow_up)
    trace = observed["decision"]
    screen = router.model["screen"]
    note = explain(model, message, trace, screen, stale=observed["stale"])
    after = snapshot(db, tid, follow_up)
    if initial != after or observed["stale"]:
        observed = dict(
            observed, eligible=False, stale=True, advice="discard", end_phase=after[1].phase
        )
        note = explain(model, message, trace, screen, stale=True)
    return dict(observed, triage=note)
