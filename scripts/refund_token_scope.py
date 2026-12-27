"""Bound exactly one current complaint and a complete request before consulting position scores."""

from __future__ import annotations

import re

from llmguard.utterance import mask, normalize
from scripts.refund_components_assertion import (
    ATTRIBUTE,
    ATTRIBUTION,
    MODIFIER,
    REVERSAL,
    assertion,
)
from scripts.refund_components_book import locate
from scripts.refund_components_consensus import risk
from scripts.refund_components_state import CUES, NEGATIVE
from scripts.refund_contrast_scope import marks
from scripts.refund_shift_eval import require
from scripts.refund_span_features import PATTERNS, support
from scripts.refund_span_fit import channel
from scripts.refund_span_rules import folded, partition, slot_text

# These outcomes are parser uncertainty only. Do not reopen any risk classification.
REVISIT = frozenset(
    (
        "context_guard",
        "prefix",
        "mixed",
        "uncertain_ending",
        "uncertain",
        "evidence_conflict",
        "possible_interference",
    )
)
SOFT = frozenset(("possible_instruction", "no_predicate", "unclear_statement", "ambiguous_tail"))
# An action word can describe how the problem arises. Keep imperative and reported text closed.
CIRCUMSTANCE = re.compile(
    r"^(?:一|才|刚|每|轻轻|稍微|用力|只要|稍|总|.{1,3}(?:起来|下去|完|得|着)).{0,9}(?:就|总|一直|还|不|没|疼|痛)|"
    r"^(?:[一-鿿]{1,3})(?:起来|下去|得|着).{1,7}(?:痛|疼|手|不.{1,4})$|"
    r"\b(?:at|with|under|in|on|before|after|during|of|upon|from) (?:the |a |first |slightest |my |its |every |light ){0,3}[a-z'-]+$|"
    r"^(?:has|have|had|is|are|was|were|does not|do not|will not|cannot|can't|keeps?|won't|fails? to)\b|"
    r"^(?:[a-z]+ )?(?:missing|stuck|wrong|loose)\b"
)
UNSUPPORTED = re.compile(
    r"应当|能不能|想要|来个|来一(?:份|个|件|次|套)|得再|另外|请|帮|另行|不必|不用|不要|还是算|等着|稍后|以后再|[嘛吗呢]$|"
    r"\b(?:do|did|will|shall|can|could|would|may) (?!(?:not|n['’]t)\b)|"
    r"\b(?:why|where|when|how|who|whom|which|what|does anyone|please|instead|someone|wish|want|kindly|another|later|next|again please)\b"
)


def candidate(d):
    if "component" in d:
        return d["action"] in ("ask", "review")
    span = d.get("span") or {}
    return d["action"] == "review" and d["reason"] in REVISIT and span.get("hold") in SOFT


def inspect_tail(focus, tail, lang, table):
    """Preserve assertion vetoes even where legacy lexical closure ran first."""
    hold = support(focus, table)
    if hold and hold not in SOFT:
        return hold
    prior = assertion(tail, lang, table)
    if prior not in (None, "unresolved_tail"):
        return prior
    if prior:
        if ATTRIBUTION.search(tail) or MODIFIER.search(tail):
            return "indirect_fault"
        if REVERSAL.search(tail):
            return "possible_recovery"
        if (
            risk(tail) == "unclear"
            or NEGATIVE.search(tail)
            and CUES[6].search(tail)
            and not CUES[7].search(tail)
        ):
            return "ambiguous_negation"
        if ATTRIBUTE.search(tail) and not (CUES[4].search(tail) or CUES[9].search(tail)):
            return "descriptive_attribute"
    if UNSUPPORTED.search(tail) or PATTERNS[7].search(tail):
        return "competing_language"
    labels = list(marks(tail, table))
    if not labels or labels[0][1] == "other":
        return "unexplained_modifier"
    if hold == "possible_instruction":
        # Only relax the lexicon when the verb is embedded in a description.
        act = [word for word, kind, score in labels if kind == "action" and score >= 21]
        if len(act) > 1 or not CIRCUMSTANCE.search(tail):
            return "possible_instruction"
    if hold in ("no_predicate", "unclear_statement", "ambiguous_tail") and not (
        any(p.search(tail) for p in (CUES[3], CUES[4], CUES[5], CUES[9], PATTERNS[0], PATTERNS[1]))
        or any(k == "fault" and score >= 20 for _, k, score in labels)
    ):
        return "insufficient_predicate"
    return None


def region(message, title, snapshot, table):
    """Return offsets into the complete masked input. The catalog is never a text prompt."""
    note, focus = partition(message, title)
    if note["hold"] or not focus or note["catalog"] not in ("matched", "unmentioned"):
        return dict(hold=note["hold"] or "not_a_free_complaint")
    lang = channel(note)
    if lang not in ("zh", "en"):
        return dict(hold="unsupported_channel")
    match = locate(snapshot, focus, lang)
    if match["hold"]:
        return dict(hold=match["hold"])
    (segment,) = [x for x in note["segments"] if x["role"] == "fault"]
    text = folded(slot_text(message, title)[0])
    # The owner may have named the service before the complaint. Restore its true
    # width before indexing the original sequence. Do not search for a similar substring.
    natural = folded(mask(normalize(message)))
    require(text.replace("[item]", folded(title)) == natural, "unexpected item substitution")
    shift = (len(title) - len("[item]")) * text[: segment["focus"]].count("[item]")
    base = segment["focus"] + shift
    start = base + match["predicate"]
    end = segment["end"] + shift
    tail = focus[match["predicate"] :]
    require(
        natural[base:end] == focus
        and natural[start:end] == tail
        and tail
        and 0 <= start < end <= len(natural),
        "predicate mismatch",
    )
    why = inspect_tail(focus, tail, lang, table)
    return dict(
        hold=why,
        lang=lang,
        start=start,
        end=end,
        subject=base + match["start"],
        subject_end=base + match["end"],
        stamp=snapshot.stamp,
        epoch=snapshot.epoch,
        context=support(focus, table),
        legacy=assertion(tail, lang, table),
    )


def crossing(text, offsets, positions, a, b):
    first = offsets[positions[0]][0]
    last = offsets[positions[-1]][1]
    # Accept whitespace attached by BPE, never borrow a letter from another role.
    return bool(text[first:a].strip() or text[b:last].strip())
