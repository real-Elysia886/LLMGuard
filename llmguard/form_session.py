"""Durable clarification state for the optional research host.

Store form metadata only. A model can request confirmation, but cannot issue a grant.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmguard.agent import validate_request
from llmguard.amount_reply import Advice, candidate
from llmguard.guard import DEFAULT_LIMIT, Order, Ticket
from llmguard.ledger import Outcome
from llmguard.providers import ProviderError
from llmguard.serde import parse
from llmguard.session import Ledger
from llmguard.utterance import mask, normalize

# These replies retract the premise of the form even if they include the grant.
_RETRACT = re.compile(
    r"不需要|改天|不是这(?:个)?(?:单|订单|笔)|单号错|不要了|先不|不用退|不退|"
    r"\b(?:not this order|wrong (?:one|order)|no need|not anymore|not today|another time)\b",
    re.I,
)


def now_seconds() -> int:
    return int(time.time())


class FormLedger(Ledger):
    """An in-flight prediction is never retried or promoted to a customer confirmation."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        limit: int = DEFAULT_LIMIT,
        clock: Callable[[], int] = now_seconds,
        lifetime: int = 900,
    ):
        if type(lifetime) is not int or lifetime <= 0:
            raise ValueError("positive form lifetime required")
        self._clock = clock
        self._lifetime = lifetime
        super().__init__(path, limit=limit)
        with self._write() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS study_forms(
                tid TEXT PRIMARY KEY REFERENCES grants, question TEXT NOT NULL,
                revision INTEGER NOT NULL, expires INTEGER, phase TEXT NOT NULL,
                child TEXT UNIQUE REFERENCES grants)""")
            db.execute("""CREATE TABLE IF NOT EXISTS study_answers(
                tid TEXT PRIMARY KEY REFERENCES study_forms, salt BLOB NOT NULL, digest BLOB NOT NULL)""")
            # Do not silently extend old waiting grants. Preserve known lineage but
            # decline to infer a deadline for a historical message.
            for tid, revision, raw in db.execute(
                "SELECT tid,revision,action FROM events JOIN journal USING(seq) "
                "WHERE reason='clarification' AND tid NOT IN (SELECT tid FROM study_forms)"
            ).fetchall():
                row = db.execute(
                    "SELECT action FROM events JOIN journal USING(seq) "
                    "WHERE tid=? AND reason='reissued'",
                    (tid,),
                ).fetchone()
                child = parse(row[0])["next_ticket"] if row else None
                db.execute(
                    "INSERT INTO study_forms VALUES(?,?,?,NULL,?,?)",
                    (tid, parse(raw)["question"], revision, "issued" if child else "legacy", child),
                )

    def __enter__(self) -> FormLedger:
        return self

    def register(
        self, ticket: Ticket, order: Order | None = None, *, require_review: bool = False
    ) -> None:
        with self._write() as db:
            super().register(ticket, order, require_review=require_review)
            db.execute(
                "UPDATE study_forms SET phase='stale' WHERE phase IN ('open','reading','confirm') "
                "AND tid IN (SELECT tid FROM grants WHERE oid=?)",
                (ticket.order_id,),
            )

    def _form(self, tid: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT question,revision,expires,phase,child FROM study_forms WHERE tid=?", (tid,)
        ).fetchone()
        if not row:
            return None
        question, rev, expires, phase, child = row
        if phase in ("open", "reading", "confirm"):
            if expires <= self._clock():
                phase = "expired"
            elif self.state(tid).revision != rev:
                phase = "stale"
            elif not super()._waiting(tid):
                phase = "closed"
            if phase in ("expired", "stale", "closed"):
                # An observed terminal state survives a restart or a clock adjustment.
                self._db.execute("UPDATE study_forms SET phase=? WHERE tid=?", (phase, tid))
        return dict(question=question, revision=rev, expires=expires, phase=phase, child=child)

    def _waiting(self, tid: str) -> bool:
        form = self._form(tid)
        return bool(form and form["phase"] in ("open", "reading", "confirm"))

    def ask(
        self, ticket: Ticket, question: str, *, observed: tuple[tuple[Any, ...], ...] | None = None
    ) -> Outcome:
        with self._write() as db:
            outcome = super().ask(ticket, question, observed=observed)
            db.execute(
                "INSERT INTO study_forms VALUES(?,?,?,?,?,NULL)",
                (
                    ticket.ticket_id,
                    question,
                    outcome.after.revision,
                    self._clock() + self._lifetime,
                    "open",
                ),
            )
            return outcome

    def receive(self, tid: str, *, follow_up: bool = False) -> Outcome:
        with self._write() as db:
            out = super().receive(tid, follow_up=follow_up)
            db.execute(
                "UPDATE study_forms SET phase='withdrawn' WHERE tid=? AND phase IN ('open','reading','confirm')",
                (tid,),
            )
            return out

    def close_form(self, ticket: Ticket) -> None:
        """Manual retirement is final even when an inference is still outstanding."""
        with self._write() as db:
            form = self._form(ticket.ticket_id)
            if (
                not form
                or form["child"]
                or self.state(ticket.ticket_id).ticket != ticket
                or not super()._waiting(ticket.ticket_id)
            ):
                raise ValueError("not a pending form")
            super().receive(ticket.ticket_id, follow_up=True)
            db.execute("UPDATE study_forms SET phase='retired' WHERE tid=?", (ticket.ticket_id,))

    def recovery(self, tid: str) -> dict[str, Any]:
        with self._write() as db:
            data = super().recovery(tid)
            form = self._form(tid)
            parent = db.execute("SELECT tid FROM study_forms WHERE child=?", (tid,)).fetchone()
            data.update(form=form, parent=parent[0] if parent else None)
            if form and form["phase"] in ("reading", "legacy", "expired", "stale"):
                data["next"] = "manual"
            return data

    def reissue(self, previous: Ticket, successor: Ticket, revision: int) -> Outcome:
        with self._write() as db:
            form = self._form(previous.ticket_id)
            if form and form["phase"] in ("open", "confirm") and form["revision"] == revision:
                out = super().reissue(previous, successor, revision)
                db.execute(
                    "UPDATE study_forms SET phase='issued',child=? WHERE tid=?",
                    (successor.ticket_id, previous.ticket_id),
                )
                return out
        # Commit any observed expiry before surfacing the failed operation.
        raise ValueError("no current form")

    def review_amount(self, tid: str, reply: str, reader: Callable[[str], bool]) -> Advice:
        """Read only the masked short reply on a current, amount-only form."""
        validate_request(reply)
        with self._write() as db:
            form = self._form(tid)
            if (
                not form
                or form["phase"] not in ("open", "reading", "confirm")
                or form["question"] != "amount"
            ):
                return Advice(False, "unavailable", False)
            ticket = self.state(tid).ticket
            # The frozen filter requires a first turn for rendering only. The compact
            # model receives exactly the masked last turn, with no synthesized context.
            if (
                _RETRACT.search(reply)
                or candidate("Refund [id].", reply, ticket.authorized_cents) is None
            ):
                self.close_form(ticket)
                return Advice(False, "scope", False)
            if form["phase"] != "open":
                previous = db.execute(
                    "SELECT salt,digest FROM study_answers WHERE tid=?", (tid,)
                ).fetchone()
                if previous and hmac.compare_digest(
                    hashlib.sha256(previous[0] + reply.encode()).digest(), previous[1]
                ):
                    return Advice(False, "already_reviewed", False)
                # A second, different message may be correcting the first.
                self.close_form(ticket)
                return Advice(False, "superseded", False)
            salt = secrets.token_bytes(16)
            db.execute(
                "INSERT INTO study_answers VALUES(?,?,?)",
                (tid, salt, hashlib.sha256(salt + reply.encode()).digest()),
            )
            stamp = self.stamp(ticket.order_id)
            db.execute("UPDATE study_forms SET phase='reading' WHERE tid=?", (tid,))
        try:
            value = reader(mask(normalize(reply)))
            if type(value) is not bool:
                raise ValueError("expected binary advice")
            reason = "confirm" if value else "manual"
        except (ValueError, TypeError, RuntimeError, OSError, ArithmeticError, ProviderError):
            value, reason = False, "invalid"
        with self._write() as db:
            form = self._form(tid)
            if not form or form["phase"] != "reading":
                return Advice(False, "stale", True)
            if self.stamp(ticket.order_id) != stamp:
                value, reason = False, "stale"
            if value:
                db.execute("UPDATE study_forms SET phase='confirm' WHERE tid=?", (tid,))
            else:
                self.close_form(ticket)
            return Advice(value, reason, True)
