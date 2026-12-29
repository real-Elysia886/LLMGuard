"""One clarification and one delivery per request in the current host contract.

The v0.4 journal remains independently replayable. The additional delivery
index holds opaque IDs and salted digests, never a copy of a customer's text.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from llmguard.guard import Proposal, Ticket, is_id
from llmguard.ledger import Ledger as HistoricalLedger
from llmguard.ledger import Outcome
from llmguard.serde import parse


class Ledger(HistoricalLedger):
    MAX_CLARIFICATION_ROUNDS = 2

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        with self._write():
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(grants)")}
            if "clarification_round" not in columns:
                self._db.execute(
                    "ALTER TABLE grants ADD COLUMN clarification_round INTEGER NOT NULL DEFAULT 0"
                )
                # A v0.4 file may already contain descendants. Reconstruct the
                # chain in journal order instead of granting a fresh budget.
                for parent, action in self._db.execute(
                    "SELECT tid,action FROM events JOIN journal USING(seq) "
                    "WHERE reason='reissued' ORDER BY seq"
                ):
                    child = parse(action)["next_ticket"]
                    self._db.execute(
                        "UPDATE grants SET clarification_round=(SELECT clarification_round+1 "
                        "FROM grants WHERE tid=?) WHERE tid=?",
                        (parent, child),
                    )

    def __enter__(self) -> Ledger:
        return self

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        # Superclass operations join this short transaction. No provider I/O here.
        with self._lock:
            if self._db.in_transaction:
                yield self._db
            else:
                with super()._write() as db:
                    yield db

    def deliver(self, tid: str, text: str, follow_up: bool, message_id: str | None) -> str:
        if message_id is None:
            return self.receive(tid, follow_up=follow_up).decision.reason
        if not is_id(message_id) or type(follow_up) is not bool:
            raise ValueError("invalid delivery ID")
        with self._write() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS deliveries("
                "mid TEXT PRIMARY KEY, tid TEXT REFERENCES grants, salt BLOB, digest BLOB)"
            )
            row = db.execute(
                "SELECT tid,salt,digest FROM deliveries WHERE mid=?", (message_id,)
            ).fetchone()
            salt = row[1] if row else secrets.token_bytes(16)
            digest = hashlib.sha256(salt + bytes([follow_up]) + text.encode()).digest()
            if row:
                if tid != row[0] or not hmac.compare_digest(row[2], digest):
                    raise ValueError("delivery ID already used")
                return "redelivery"
            reason = self.receive(tid, follow_up=follow_up).decision.reason
            db.execute("INSERT INTO deliveries VALUES(?,?,?,?)", (message_id, tid, salt, digest))
            return reason

    def stamp(self, oid: str) -> tuple[tuple[Any, ...], ...]:
        """Order-local version includes grants and checkpoints, even without a balance change."""
        with self._lock:
            return tuple(
                self._db.execute(
                    """SELECT g.tid,g.amount,g.closed,o.revision,d.action,
                   (SELECT MAX(seq) FROM events e WHERE e.tid=g.tid)
                   FROM grants g JOIN orders o ON o.oid=g.oid
                   LEFT JOIN drafts d ON d.tid=g.tid WHERE g.oid=? ORDER BY g.tid""",
                    (oid,),
                )
            )

    def _has_successor(self, tid: str) -> bool:
        return (
            self._db.execute(
                "SELECT 1 FROM events WHERE tid=? AND reason='reissued' LIMIT 1", (tid,)
            ).fetchone()
            is not None
        )

    def _waiting(self, tid: str) -> bool:
        return self._db.execute(
            "SELECT reason FROM events WHERE tid=? ORDER BY seq DESC LIMIT 1", (tid,)
        ).fetchone() == ("clarification",)

    def dispatch(self, tid: str, proposal: Proposal) -> Outcome:
        # Reject a raw call *before* dispatch on a waiting form. Do not append a
        # misleading cancellation, or let a rejected tool consume the form.
        with self._write():
            if self._waiting(tid):
                raise ValueError("awaiting a signed reply, no tool is available")
            return super().dispatch(tid, proposal)

    def eligible(
        self, ticket: Ticket, question: str, observed: tuple[tuple[Any, ...], ...]
    ) -> bool:
        with self._write():
            s = self.state(ticket.ticket_id)
            round_row = self._db.execute(
                "SELECT clarification_round FROM grants WHERE tid=?", (ticket.ticket_id,)
            ).fetchone()
            if (
                s.closed
                or s.committed
                or s.ticket != ticket
                or self._has_successor(ticket.ticket_id)
                or round_row is None
                or round_row[0] >= self.MAX_CLARIFICATION_ROUNDS
            ):
                return False
            if not ticket.authorized_cents and question != "request":
                return False
            current = self.stamp(ticket.order_id)
            if current != observed:
                return False
            return all(
                tid == ticket.ticket_id
                or (not self._waiting(tid) and (closed or self.state(tid).committed))
                for tid, _, closed, _, _, _ in current
            )

    def reissue(self, previous: Ticket, successor: Ticket, revision: int) -> Outcome:
        """Reissue one bounded successor and stop an unbounded clarification chain."""
        tid = previous.ticket_id
        with self._write() as db:
            round_row = db.execute(
                "SELECT clarification_round FROM grants WHERE tid=?", (tid,)
            ).fetchone()
            if not round_row or not 0 <= round_row[0] < self.MAX_CLARIFICATION_ROUNDS:
                raise ValueError("clarification limit reached")
            outcome = super().reissue(previous, successor, revision)
            db.execute(
                "UPDATE grants SET clarification_round=? WHERE tid=?",
                (round_row[0] + 1, successor.ticket_id),
            )
            return outcome

    def ask(
        self, ticket: Ticket, question: str, *, observed: tuple[tuple[Any, ...], ...] | None = None
    ) -> Outcome:
        with self._write():
            if observed is None:
                observed = self.stamp(ticket.order_id)
            if not self.eligible(ticket, question, observed):
                raise ValueError("stale or ineligible clarification")
            return super().ask(ticket, question)

    def recovery(self, tid: str) -> dict[str, Any]:
        """Describe a possible next step without executing any tool."""
        with self._write() as db:
            s = self.state(tid)
            row = db.execute("SELECT action FROM drafts WHERE tid=?", (tid,)).fetchone()
            round_row = db.execute(
                "SELECT clarification_round FROM grants WHERE tid=?", (tid,)
            ).fetchone()
            if round_row is None:
                raise ValueError("unknown ticket")
            clarification_round = round_row[0]
            saved = Proposal.from_object(parse(row[0])).tool if row else None
            received = (
                db.execute(
                    "SELECT 1 FROM events WHERE tid=? AND reason='received'", (tid,)
                ).fetchone()
                is not None
            )
            if s.committed:
                step = "receipt"
            elif s.closed:
                step = (
                    "reissue"
                    if self._waiting(tid) and clarification_round < self.MAX_CLARIFICATION_ROUNDS
                    else "manual"
                    if self._waiting(tid)
                    else "closed"
                )
            elif s.pending == s.revision:
                step = "review"
            elif s.approved == s.revision:
                step = "submit"
            elif s.seen is not None and s.seen != s.revision and saved:
                step = "refresh"
            elif saved == "lookup" and s.seen == s.revision:
                step = "read"
            elif saved:
                step = "resume"
            elif received:
                step = "manual"
            else:
                step = "receive"
            return dict(
                ticket=tid,
                received=received,
                saved=saved,
                closed=s.closed,
                revision=s.revision,
                committed=s.committed,
                next=step,
                clarification_round=clarification_round,
                clarification_remaining=max(0, self.MAX_CLARIFICATION_ROUNDS - clarification_round),
                remaining_cents=s.order.available,
            )

    def view(self, oid: str, tid: str) -> tuple[dict[str, Any], dict[str, Any]]:
        # snapshot() uses its own deferred read transaction. Detect a writer in
        # another connection between the snapshot and recovery reads.
        with self._lock:
            for _ in range(4):
                before = self._db.execute("PRAGMA data_version").fetchone()
                snapshot = self.snapshot(oid)
                names = {s.ticket.ticket_id for s in snapshot["states"]}
                active = next((k for k in ("REPLY2", "REPLY") if k in names), tid)
                current = self.recovery(active)
                if before == self._db.execute("PRAGMA data_version").fetchone():
                    return snapshot, current
        raise ValueError("order changed during read")
