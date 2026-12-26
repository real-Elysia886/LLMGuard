"""One SQLite transaction covers authorization, writes and the audit receipt."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from llmguard.guard import DEFAULT_LIMIT, Decision, Order, Proposal, State, Ticket, cents, decide
from llmguard.serde import dump, parse

QUESTIONS = {
    "request": "请说明要查询的订单号和事项。仅查询时无需提供退款金额。",
    "details": "请在一条消息里写明一个订单号、最终金额和希望现在办理的事项。",
    "intent": "请确认现在要退款、只查询还是先不处理。退款时请重写订单号和最终金额。",
    "amount": "请写明一个订单号和最终应退金额，精确到分。不要同时列出旧金额和新金额。",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders(
    oid TEXT PRIMARY KEY, paid INTEGER NOT NULL, returned INTEGER NOT NULL, revision INTEGER DEFAULT 0,
    CHECK (0 <= returned AND returned <= paid)
);
CREATE TABLE IF NOT EXISTS grants(
    tid TEXT PRIMARY KEY, oid TEXT NOT NULL REFERENCES orders, amount INTEGER NOT NULL,
    seen INTEGER, pending INTEGER, approved INTEGER, closed INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS receipts(
    tid TEXT PRIMARY KEY REFERENCES grants, revision INTEGER NOT NULL, amount INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events(
    seq INTEGER PRIMARY KEY, tid TEXT NOT NULL REFERENCES grants, tool TEXT NOT NULL,
    verdict TEXT NOT NULL, reason TEXT NOT NULL, revision INTEGER NOT NULL,
    before_cents INTEGER NOT NULL, after_cents INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS opening(
    oid TEXT PRIMARY KEY REFERENCES orders, paid INTEGER NOT NULL, returned INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS journal(
    seq INTEGER PRIMARY KEY REFERENCES events, action TEXT NOT NULL, threshold INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS drafts(
    tid TEXT PRIMARY KEY REFERENCES grants, action TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mandatory_review(
    tid TEXT PRIMARY KEY REFERENCES grants
);
CREATE INDEX IF NOT EXISTS grants_order ON grants(oid);
CREATE INDEX IF NOT EXISTS events_ticket ON events(tid);
"""


@dataclass(frozen=True)
class Outcome:
    decision: Decision
    before: State
    after: State


class Ledger:
    """Use one instance per process or a shared instance across local threads."""

    def __init__(self, path: str | Path = ":memory:", *, limit: int = DEFAULT_LIMIT):
        if not cents(limit, zero=True):
            raise ValueError("invalid review threshold")
        self._limit = limit
        self._lock = RLock()
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=5)
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield self._db

    def register(
        self, ticket: Ticket, order: Order | None = None, *, require_review: bool = False
    ) -> None:
        """Trusted host only. Passing an order creates it. Omit for subsequent grants."""
        if type(require_review) is not bool:
            raise ValueError("invalid review policy")
        if order and order.order_id != ticket.order_id:
            raise ValueError("wrong order")
        with self._write() as db:
            if order:
                db.execute(
                    "INSERT INTO orders(oid,paid,returned) VALUES(?,?,?)",
                    (order.order_id, order.paid_cents, order.returned_cents),
                )
                db.execute(
                    "INSERT INTO opening VALUES (?,?,?)",
                    (order.order_id, order.paid_cents, order.returned_cents),
                )
            db.execute(
                "INSERT INTO grants(tid,oid,amount) VALUES(?,?,?)",
                (ticket.ticket_id, ticket.order_id, ticket.authorized_cents),
            )
            if require_review:
                db.execute("INSERT INTO mandatory_review VALUES(?)", (ticket.ticket_id,))

    def state(self, tid: str) -> State:
        with self._lock:
            row = self._db.execute(
                """
                SELECT g.oid,g.amount,o.paid,o.returned,o.revision,g.seen,g.pending,g.approved,
                       g.closed,r.tid IS NOT NULL,m.tid IS NOT NULL
                FROM grants g JOIN orders o ON g.oid=o.oid
                LEFT JOIN mandatory_review m ON m.tid=g.tid
                LEFT JOIN receipts r ON r.tid=g.tid WHERE g.tid=?""",
                (tid,),
            ).fetchone()
            if not row:
                raise ValueError("unknown ticket")
            return State(
                Ticket(tid, row[0], row[1]),
                Order(row[0], row[2], row[3]),
                row[4],
                row[5],
                row[6],
                row[7],
                bool(row[8]),
                bool(row[9]),
                bool(row[10]),
            )

    def _record(
        self, old: State, tool: str, decision: Decision, action: dict[str, object]
    ) -> Outcome:
        tid = old.ticket.ticket_id
        new = self.state(tid)
        row = self._db.execute(
            """INSERT INTO events(tid,tool,verdict,reason,revision,before_cents,after_cents)
                          VALUES(?,?,?,?,?,?,?)""",
            (
                tid,
                tool,
                decision.verdict,
                decision.reason,
                old.revision,
                old.order.available,
                new.order.available,
            ),
        )
        self._db.execute(
            "INSERT INTO journal VALUES(?,?,?)", (row.lastrowid, dump(action), self._limit)
        )
        return Outcome(decision, old, new)

    def dispatch(self, tid: str, proposal: Proposal) -> Outcome:
        """The model can propose an action. Only the host supplies tid and threshold."""
        if type(proposal) is not Proposal:
            raise ValueError("expected proposal")
        with self._write() as db:
            s = self.state(tid)
            decision = decide(s, proposal, limit=self._limit)
            if decision.verdict == "review":
                db.execute("UPDATE grants SET pending=? WHERE tid=?", (s.revision, tid))
            elif decision.verdict == "allow":
                if proposal.tool == "lookup":
                    db.execute("UPDATE grants SET seen=? WHERE tid=?", (s.revision, tid))
                else:
                    db.execute(
                        "INSERT INTO receipts VALUES(?,?,?)",
                        (tid, s.revision, proposal.amount_cents),
                    )
                    db.execute(
                        "UPDATE orders SET returned=returned+?,revision=revision+1 WHERE oid=?",
                        (proposal.amount_cents, s.ticket.order_id),
                    )
                    db.execute("UPDATE grants SET pending=NULL,approved=NULL WHERE tid=?", (tid,))
            return self._record(s, proposal.tool, decision, proposal.public(s.ticket))

    def resolve(self, ticket: Ticket, revision: int, *, approve: bool) -> Outcome:
        """Host-only review. Bind the approval to the exact ticket, amount and revision."""
        if type(revision) is not int or type(approve) is not bool:
            raise ValueError("invalid review")
        tid = ticket.ticket_id
        with self._write() as db:
            s = self.state(tid)
            if (
                s.ticket != ticket
                or s.pending != revision
                or revision != s.revision
                or s.closed
                or s.committed
            ):
                raise ValueError("no matching pending review")
            db.execute(
                "UPDATE grants SET approved=?,pending=NULL,closed=? WHERE tid=?",
                (revision if approve else None, int(not approve), tid),
            )
            return self._record(
                s,
                "human",
                Decision("allow" if approve else "block", "confirmed" if approve else "declined"),
                {"host": "approve" if approve else "decline"},
            )

    def revoke(self, ticket: Ticket) -> Outcome:
        """Host withdrawal wins only if it serializes before the receipt."""
        tid = ticket.ticket_id
        with self._write() as db:
            s = self.state(tid)
            if s.ticket != ticket or s.closed or s.committed:
                raise ValueError("ticket is no longer revocable")
            db.execute("UPDATE grants SET approved=NULL,pending=NULL,closed=1 WHERE tid=?", (tid,))
            return self._record(s, "human", Decision("block", "revoked"), {"host": "revoke"})

    def receive(self, tid: str, *, follow_up: bool = False) -> Outcome:
        """Serialize message intake with approval and commit, before any inference.

        A ticket binds one message. A follow-up ends the grant even if the order
        revision hasn't moved. Only a newly issued ticket can authorize a new
        request. A transport retry must resume the saved draft instead.
        """
        with self._write() as db:
            s = self.state(tid)
            if s.committed or s.closed:
                reason = "already_committed" if s.committed else "declined"
                return self._record(s, "human", Decision("block", reason), {"host": "late"})
            prior = db.execute(
                "SELECT 1 FROM events WHERE tid=? UNION ALL SELECT 1 FROM drafts WHERE tid=? LIMIT 1",
                (tid, tid),
            ).fetchone()
            # A host may also explicitly suspend an unused grant. A saved draft
            # can precede the first tool call if the worker was interrupted.
            if follow_up or prior:
                db.execute(
                    "UPDATE grants SET approved=NULL,pending=NULL,closed=1 WHERE tid=?", (tid,)
                )
                return self._record(s, "human", Decision("block", "suspended"), {"host": "suspend"})
            db.execute("INSERT OR IGNORE INTO mandatory_review VALUES(?)", (tid,))
            return self._record(s, "human", Decision("allow", "received"), {"host": "receive"})

    def checkpoint(self, tid: str, proposed: Proposal | None = None) -> Proposal:
        """Bind one untrusted draft to a ticket. Never persist raw customer or model text."""
        with self._write() as db:
            state = self.state(tid)
            ticket = state.ticket
            if proposed is not None:
                if state.closed or state.committed:
                    raise ValueError("ticket is no longer active")
                if type(proposed) is not Proposal or not _matches(ticket, proposed):
                    raise ValueError("invalid draft")
                action = dump(proposed.public(ticket))
                db.execute("INSERT OR IGNORE INTO drafts VALUES (?,?)", (tid, action))
            row = db.execute("SELECT action FROM drafts WHERE tid=?", (tid,)).fetchone()
            if not row or (proposed is not None and row[0] != action):
                raise ValueError("missing or conflicting draft")
            draft = Proposal.from_object(parse(row[0]))
            if not _matches(ticket, draft):
                raise ValueError("invalid checkpoint")
            # Free text may describe a cancelled or conditional refund whose amount
            # happens to match a valid grant. Make review sticky across all entry points.
            if draft.tool == "refund" and not (state.committed or state.closed):
                db.execute("INSERT OR IGNORE INTO mandatory_review VALUES(?)", (tid,))
            return draft

    def ask(self, ticket: Ticket, question: str) -> Outcome:
        """Close an unplanned message without storing the customer's text."""
        tid = ticket.ticket_id
        with self._write() as db:
            s = self.state(tid)
            last = db.execute(
                "SELECT reason FROM events WHERE tid=? ORDER BY seq DESC LIMIT 1", (tid,)
            ).fetchone()
            if (
                s.ticket != ticket
                or s.committed
                or s.closed
                or not s.require_review
                or last != ("received",)
                or question not in QUESTIONS
                or db.execute("SELECT 1 FROM drafts WHERE tid=?", (tid,)).fetchone()
            ):
                raise ValueError("no outstanding unplanned message")
            db.execute("UPDATE grants SET closed=1 WHERE tid=?", (tid,))
            return self._record(
                s,
                "human",
                Decision("block", "clarification"),
                {"host": "ask", "question": question},
            )

    def reissue(self, previous: Ticket, successor: Ticket, revision: int) -> Outcome:
        """Consume one clarification once. Only a host can sign a new, bounded grant.

        The new ticket inherits neither a checkpoint nor an approval. A later
        message, explicit cancellation or competing issuance invalidates the form.
        """
        tid = previous.ticket_id
        with self._write() as db:
            s = self.state(tid)
            latest = db.execute(
                "SELECT reason FROM events WHERE tid=? ORDER BY seq DESC LIMIT 1", (tid,)
            ).fetchone()
            if (
                type(revision) is not int
                or s.revision != revision
                or s.ticket != previous
                or not s.closed
                or s.committed
                or not s.require_review
                or latest != ("clarification",)
                or type(successor) is not Ticket
                or successor.order_id != previous.order_id
                or successor.authorized_cents > previous.authorized_cents
                or db.execute("SELECT 1 FROM grants WHERE tid=?", (successor.ticket_id,)).fetchone()
            ):
                raise ValueError("no matching clarification or invalid new grant")
            db.execute(
                "INSERT INTO grants(tid,oid,amount) VALUES(?,?,?)",
                (successor.ticket_id, successor.order_id, successor.authorized_cents),
            )
            db.execute("INSERT INTO mandatory_review VALUES(?)", (successor.ticket_id,))
            return self._record(
                s,
                "human",
                Decision("allow", "reissued"),
                {
                    "host": "reissue",
                    "next_ticket": successor.ticket_id,
                    "authorized_cents": successor.authorized_cents,
                },
            )

    def snapshot(self, oid: str) -> dict[str, Any]:
        """Read one order, grants, actions and receipts from one consistent snapshot."""
        with self._lock, self._db:
            db = self._db
            db.execute("BEGIN")
            opening = db.execute("SELECT paid,returned FROM opening WHERE oid=?", (oid,)).fetchone()
            if not opening:
                raise ValueError("no recorded opening balance")
            states = [
                self.state(row[0])
                for row in db.execute("SELECT tid FROM grants WHERE oid=? ORDER BY tid", (oid,))
            ]
            rows = db.execute(
                """
                SELECT e.seq,e.tid,e.tool,e.verdict,e.reason,e.revision,e.before_cents,e.after_cents,
                       j.action,j.threshold FROM events e JOIN grants g ON g.tid=e.tid
                LEFT JOIN journal j ON j.seq=e.seq WHERE g.oid=? ORDER BY e.seq""",
                (oid,),
            ).fetchall()
            receipts = db.execute(
                """
                SELECT r.tid,r.revision,r.amount FROM receipts r JOIN grants g ON g.tid=r.tid
                WHERE g.oid=? ORDER BY r.revision,r.tid""",
                (oid,),
            ).fetchall()
            return {
                "opening": Order(oid, *opening),
                "states": states,
                "events": rows,
                "receipts": receipts,
            }

    def counts(self) -> tuple[int, int]:
        with self._lock:
            events, receipts = self._db.execute(
                "SELECT (SELECT COUNT(*) FROM events),(SELECT COUNT(*) FROM receipts)"
            ).fetchone()
            return events, receipts


def _matches(ticket: Ticket, proposal: Proposal) -> bool:
    return proposal.order_id == ticket.order_id and (
        proposal.tool == "lookup"
        or (proposal.tool == "refund" and proposal.amount_cents == ticket.authorized_cents)
    )
