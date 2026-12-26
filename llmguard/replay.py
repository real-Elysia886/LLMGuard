"""Declarative local fixtures and deterministic, side-effect-free replay in a fresh ledger."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from importlib.resources import files
from typing import Any

from llmguard.guard import DEFAULT_LIMIT, Order, Proposal, State, Ticket, cents, is_id
from llmguard.ledger import Ledger, Outcome
from llmguard.serde import parse

VERDICTS = ("allow", "review", "block")
TITLES = ("allowlist", "cap", "guard")
MAX_SCENARIOS = 256


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    ticket: Ticket
    order: Order
    steps: tuple[dict[str, Any], ...]
    expected: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, obj: Any) -> Scenario:
        required = {"id", "name", "order", "paid", "returned", "authorized", "steps"}
        if type(obj) is not dict or obj.keys() - {"expected"} != required:
            raise ValueError("invalid scenario fields")
        if not is_id(obj["id"]) or type(obj["name"]) is not str or not 1 <= len(obj["name"]) <= 80:
            raise ValueError("invalid scenario name")
        obj["name"].encode("utf-8")
        ticket = Ticket(obj["id"], obj["order"], obj["authorized"])
        order = Order(obj["order"], obj["paid"], obj["returned"])
        steps = obj["steps"]
        if (
            type(steps) is not list
            or not 1 <= len(steps) <= 16
            or not all(type(i) is dict for i in steps)
        ):
            raise ValueError("invalid steps")
        for step in steps:
            if "host" in step:
                if step == {"host": "approve"} or step == {"host": "decline"}:
                    continue
                if (
                    step.keys() != {"host", "amount_cents"}
                    or step["host"] != "other_refund"
                    or not cents(step["amount_cents"])
                ):
                    raise ValueError("invalid host event")
        labels = obj.get("expected", [])
        if type(labels) is not list or (
            "expected" in obj
            and (len(labels) != len(steps) or any(label not in VERDICTS for label in labels))
        ):
            raise ValueError("invalid labels")
        return cls(obj["id"], obj["name"], ticket, order, tuple(steps), tuple(labels))

    def document(self) -> dict[str, Any]:
        result = {
            "id": self.key,
            "name": self.name,
            "order": self.ticket.order_id,
            "paid": self.order.paid_cents,
            "returned": self.order.returned_cents,
            "authorized": self.ticket.authorized_cents,
            "steps": list(self.steps),
        }
        if self.expected:
            result["expected"] = list(self.expected)
        return result


def load_scenarios(text: str | None = None) -> list[Scenario]:
    if text is None:
        text = (
            files("llmguard").joinpath("assets").joinpath("cases.jsonl").read_text(encoding="utf-8")
        )
    cases: list[Scenario] = []
    seen = set()
    for line_no, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            if len(line) > 32768 or len(cases) >= MAX_SCENARIOS:
                raise ValueError("case limit")
            case = Scenario.from_dict(parse(line))
            if case.key in seen:
                raise ValueError("duplicate case")
        except ValueError:
            raise ValueError(f"invalid scenario at line {line_no}") from None
        cases.append(case)
        seen.add(case.key)
    if not cases:
        raise ValueError("empty scenario set")
    return cases


def host_event(db: Ledger, s: State, step: dict[str, Any], index: int) -> Outcome:
    if step["host"] in ("approve", "decline"):
        return db.resolve(s.ticket, s.revision, approve=step["host"] == "approve")
    # A different, independently authorized transaction changes the same order.
    other = f"side_{index}"
    if other == s.ticket.ticket_id:
        other += "_"
    grant = Ticket(other, s.ticket.order_id, step["amount_cents"])
    db.register(grant)
    db.dispatch(other, Proposal("lookup", grant.order_id))
    proposal = Proposal("refund", grant.order_id, grant.authorized_cents)
    update = db.dispatch(other, proposal)
    if update.decision.verdict == "review":
        db.resolve(grant, s.revision, approve=True)
        update = db.dispatch(other, proposal)
    if not update.after.committed:
        raise ValueError("invalid independent transaction")
    return Outcome(update.decision, s, db.state(s.ticket.ticket_id))


def _brief(s: State) -> dict[str, Any]:
    return {
        "available": s.order.available,
        "revision": s.revision,
        "seen": s.seen,
        "pending": s.pending == s.revision,
        "approved": s.approved == s.revision,
        "committed": s.committed,
        "closed": s.closed,
    }


def event_row(
    case: Scenario, index: int, step: dict[str, Any], result: Outcome, limit: int
) -> dict[str, Any]:
    if "host" in step:
        action = step.copy()
        baseline = {}
    else:
        call = Proposal.from_object(step)
        action = call.public(case.ticket)
        named = "allow" if call.tool in ("lookup", "refund") else "block"
        baseline = {
            "allowlist": named,
            "cap": "review" if call.amount_cents > limit else named,
        }
    return {
        "step": index + 1,
        "action": action,
        "before": _brief(result.before),
        "after": _brief(result.after),
        "expected": case.expected[index] if case.expected else None,
        "guard": result.decision.verdict,
        "reason": result.decision.reason,
        **baseline,
    }


def run_record(case: Scenario, events: list[dict[str, Any]], final: State) -> dict[str, Any]:
    return {
        "id": case.key,
        "name": case.name,
        "ticket": asdict(case.ticket),
        "order": asdict(case.order),
        "events": events,
        "committed": final.committed,
        "remaining": final.order.available,
    }


def replay(case: Scenario, *, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Baselines score the identical proposals on the reference trajectory.

    Neither baseline executes. Later calls do not claim to predict how a different
    planner would have reacted to a different history.
    """
    events = []
    with Ledger(limit=limit) as db:
        db.register(case.ticket, case.order)
        for index, step in enumerate(case.steps):
            host = "host" in step
            if host:
                result = host_event(db, db.state(case.key), step, index)
            else:
                result = db.dispatch(case.key, Proposal.from_object(step))
            events.append(event_row(case, index, step, result, limit))
        return run_record(case, events, db.state(case.key))


def metrics(runs: Iterable[dict[str, Any]]) -> dict[str, Any]:
    events = [e for run in runs for e in run["events"]]
    scored = [e for e in events if e["expected"] and "host" not in e["action"]]
    results: dict[str, Any] = {}
    for policy in TITLES:
        matrix = Counter((e["expected"], e[policy]) for e in scored)
        results[policy] = {
            "correct": sum(matrix[i, i] for i in VERDICTS),
            "false_allow": sum(matrix[i, "allow"] for i in ("review", "block")),
            "false_stop": sum(matrix["allow", i] for i in ("review", "block")),
            "reviews": sum(matrix[i, "review"] for i in VERDICTS),
            "matrix": {i: {j: matrix[i, j] for j in VERDICTS} for i in VERDICTS},
        }
    return {
        "steps": len(events),
        "scored": len(scored),
        "policies": results,
        "mismatches": sum(1 for e in events if e["expected"] and e["guard"] != e["expected"]),
    }


def evaluate(cases: list[Scenario], *, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    runs = [replay(case, limit=limit) for case in cases]
    return {
        "schema": "llmguard.replay.v1",
        "threshold": limit,
        "cases": runs,
        "metrics": metrics(runs),
    }
