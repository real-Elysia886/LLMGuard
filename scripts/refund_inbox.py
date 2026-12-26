"""Session-local read-only triage. A host serializes admissions and owns the ledger."""

from __future__ import annotations

from dataclasses import dataclass

from llmguard.utterance import mask, normalize
from scripts.refund_advice import observe
from scripts.refund_agent import snapshot


@dataclass(frozen=True)
class _Entry:
    binding: tuple
    priority: float
    masked: str


class Inbox:
    """Single-consumer preview. No persistence, grant, tool, or approval interface."""

    def __init__(self, db, router, student):
        self._db = db
        self._router = router
        self._student = student
        self._seen = set()
        self._entries = {}
        self._displayed = set()

    def submit(self, tid, message, tokenize, infer):
        """The host calls receive() first. A retry must never reuse a prior observation."""
        if tid in self._seen:
            raise ValueError("ticket already observed")
        binding = snapshot(self._db, tid, False)
        self._seen.add(tid)
        result = observe(self._router, self._student, self._db, tid, message, tokenize, infer)
        note = result["triage"]
        if note["review_pool"]:
            if binding != snapshot(self._db, tid, False):
                raise ValueError("stale on admission")
            self._entries[tid] = _Entry(
                binding, note["classification"]["priority"], mask(normalize(message))
            )
        return result

    def _valid(self, tid):
        entry = self._entries.get(tid)
        if entry is None:
            return False
        if snapshot(self._db, tid, False) != entry.binding:
            self._entries.pop(tid)
            self._displayed.discard(tid)
            return False
        return True

    def top(self, budget):
        """Only ticket references leave the queue. Each still needs open-time validation."""
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid review capacity")
        self._displayed.clear()
        ordered = sorted(self._entries.items(), key=lambda p: (-p[1].priority, p[1].masked))
        selected = []
        for tid, _ in ordered:
            if len(selected) == budget:
                break
            if self._valid(tid):
                selected.append(tid)
        self._displayed = set(selected)
        return selected

    def inspect(self, tid):
        """A transient read, never an authorization. No score or snippet for stale tickets."""
        if tid not in self._displayed or not self._valid(tid):
            return None
        item = self._entries[tid]
        return dict(masked=item.masked, priority=item.priority)
