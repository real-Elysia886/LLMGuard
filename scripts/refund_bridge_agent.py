"""A research-only bridge from soft parser holds to the fixed clarification question."""

from __future__ import annotations

import math
import re

from llmguard.utterance import mask, normalize
from scripts.refund_bridge_model import MODEL, features, vector_features
from scripts.refund_eval import read
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_research_host import observe
from scripts.refund_sequence import SequenceAgent
from scripts.refund_shift_eval import require
from scripts.refund_span_rules import folded
from scripts.refund_token_scope import locate

# These are only clause boundaries. The host still checks the exact proposal
# against the ticket before the bridge can run.
REQUEST_START = re.compile(
    r"(?i)(?<![a-z])(?:please|could you|can i|i (?:want|need|request|would like|would love|am requesting)"
    r"|i['’]d like|mind sending|any chance of|get(?:ting)? my|need a refund|refund me|"
    r"can you refund|could you refund|give me|return|refund|reimburse)\b"
    r"|请|麻烦|申请|要求|想(?:要)?退|我想|希望|求退|退|拿回|要回|还我|给我|这笔|订单|我付给|我在\s+\[id\]"
)
REQUEST_WORD = re.compile(
    r"(?i)(?:refund|reimburse|return|give me back|want [^.!?。！？]*back|"
    r"need [^.!?。！？]*back|have [^.!?。！？]*back|back for|money back|fee back|"
    r"payment back|退|拿回|要回|还我)"
)
SEPARATORS = " \t\r\n.,;!?。；，！？、"
# A few compact operation clauses survive the generic span rules because they
# are grammatical inside a fault sentence. Keep them outside the model. They
# are a hard host veto and can never be softened by a score.
INTERFERENCE = re.compile(
    r"附带|顺带|另外|并且|同时|换成|改成|调到|调成|降到底|升到底|"
    r"向(?:内|外|左|右|上|下)收|朝(?:内|外|左|右|上|下)调|(?:逆|顺)时针|"
    r"\b(?:switch|change|move|add|remove|mix|convert|lower|reduce|fit|space)\s+"
    r"(?:to|in|behind|slower|sideways|protective|silent|pressure|apart|oil|mono|fully|separately)\b",
    re.I,
)
SOFT_HOLDS = frozenset({"possible_instruction", "ambiguous_negation"})
SOFT_MARGIN = 0.05


def request_prefix(text):
    """Find a complete request suffix and return the preceding complaint."""
    starts = []
    for match in REQUEST_START.finditer(text):
        left = text[: match.start()]
        if left and not re.search(r"[\s.!?。！？；，、]$", left) and text[match.start() - 1] != "]":
            continue
        suffix = text[match.start() :]
        if "[id]" in suffix and "[sum]" in suffix and REQUEST_WORD.search(suffix):
            starts.append(match.start())
    # Compact Chinese forms put the order before the verb, for example
    # ``[id] 这单退 [sum]``.
    for match in re.finditer(r"\[id\]", text):
        suffix = text[match.start() :]
        if "[sum]" in suffix and REQUEST_WORD.search(suffix):
            starts.append(match.start())
    # Use the first complete request boundary. Choosing a later ``I want`` or
    # ``my`` can leave an earlier request clause in the complaint and turn a
    # clean message into a false parser hold.
    for start in sorted(set(starts)):
        prefix = text[:start].strip(SEPARATORS)
        suffix = text[start:].strip(SEPARATORS)
        if prefix and suffix:
            return prefix, suffix, start
    return None


def locate_complaint(message, title, snapshot, table):
    """Locate one complaint before the request without rewriting customer text."""
    text = folded(mask(normalize(message)))
    found = request_prefix(text)
    if not found:
        return dict(hold="no_complete_request")
    prefix, suffix, start = found
    if INTERFERENCE.search(prefix):
        return dict(hold="host_interference", prefix=prefix, suffix=suffix)
    return describe(found, snapshot, table)


def describe(found, snapshot, table):
    """Component description only. Authorization also requires the full prefix check."""
    prefix, suffix, start = found
    lang = "zh" if re.search("[一-鿿]", prefix) else "en"
    match = locate(snapshot, prefix, lang)
    if match["hold"]:
        return dict(hold=match["hold"], prefix=prefix, suffix=suffix)
    tail = prefix[match["predicate"] :]
    # A bridge never overrules the existing assertion and operation checks.
    from scripts.refund_token_scope import inspect_tail

    why = inspect_tail(prefix, tail, lang, table)
    if why:
        return dict(hold=why, prefix=prefix, suffix=suffix)
    return dict(
        hold=None,
        lang=lang,
        prefix=prefix,
        suffix=suffix,
        start=start,
        subject=match["start"],
        subject_end=match["end"],
        predicate=match["predicate"],
    )


class Bridge:
    def __init__(self, doc=None):
        doc = read(MODEL) if doc is None else doc
        require(doc["schema"] == "llmguard.refund.bridge.v1", "bridge schema")
        self.cut = doc["cut"]
        self.weights = tuple(doc["weights"])
        self.bias = doc["bias"]
        require(len(self.weights) == 1024 + len(features("")), "bridge width")

    def score(self, text, vector):
        x = vector_features(text, tuple(vector))
        value = math.fsum(a * b for a, b in zip(self.weights, x, strict=True)) + self.bias
        require(math.isfinite(value), "non-finite bridge score")
        return round(value, 7)

    def accepts(self, text, vector):
        return self.score(text, vector) >= self.cut


class BridgeAgent:
    """Wrap the frozen SequenceAgent while preserving its host and ledger checks."""

    def __init__(
        self, origin=Origin.UNKNOWN, *, catalog=None, book=None, model=None, offline=False
    ):
        self.sequence = SequenceAgent(origin, catalog=catalog, book=book, offline=offline)
        self.bridge = Bridge(model)
        self.offline = offline

    @property
    def book(self):
        return self.sequence.book

    @property
    def catalog(self):
        return self.sequence.catalog

    @property
    def origin(self):
        return self.sequence.origin

    def observe(self, db, tid, message, tokenize, infer, *, ask=False):
        return observe(self, self.sequence.observe, db, tid, message, tokenize, infer, ask)

    def refine(self, ctx, d):
        from scripts.refund_span_rules import invalid

        if (
            d["reason"] != "context_guard"
            or ctx.calls
            or d["action"] != "review"
            or ctx.infer is None
            or invalid(ctx.message)
        ):
            return
        text = ctx.text
        if "#" in text or any(c.isdecimal() for c in text):
            return
        scope = locate_complaint(ctx.message, ctx.title, ctx.snapshot, self.sequence.base.table)
        soft = scope["hold"] in SOFT_HOLDS
        if (scope["hold"] and not soft) or not ctx.eligible():
            d["bridge"] = dict(scope=scope, accepted=False)
            return
        data = ctx.extend(d)
        if data is None:
            return
        score = self.bridge.score(text, data.last)
        require(type(score) is float and math.isfinite(score), "invalid bridge score")
        cut = self.bridge.cut + (SOFT_MARGIN if soft else 0.0)
        d["bridge"] = dict(
            scope=scope,
            score=score,
            cut=cut,
            model_cut=self.bridge.cut,
            accepted=score >= cut,
            soft_hold=soft,
        )
        d["sequence"] = dict(
            ids=data.ids,
            offsets=data.offsets,
            binding=digest([text, data.ids, data.offsets, data.last]),
        )
        if score >= cut:
            d.update(action="ask", reason="bridge_request")
