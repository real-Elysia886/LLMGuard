"""Attach an optional, read-only triage note inside a host snapshot boundary."""

from __future__ import annotations

import hashlib

from llmguard.serde import parse
from scripts.refund_agent import AgentContext, snapshot
from scripts.refund_eval import read
from scripts.refund_inquiries import LOCK, MODEL
from scripts.refund_intent import INTENTS, SCHEMA, Student, contract


def reviewer():
    # Load the frozen model without fitting, loading training examples or recalibrating on dev.
    raw = MODEL.read_bytes()
    if read(LOCK)["student"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("mismatched review classifier")
    model = parse(raw.decode("utf8"))
    if (
        model["schema"] != SCHEMA
        or model["classes"] != list(INTENTS)
        or model["models"]["ending"]["name"] != "ending"
    ):
        raise ValueError("invalid review model")
    return Student(model["models"]["ending"])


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
