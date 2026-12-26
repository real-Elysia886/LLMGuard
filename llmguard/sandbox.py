"""Enumerate a small, finite interactive demo using the real ledger at build time.

Every UI transition is a recorded outcome. Including state in the node key lets retries
and other cycles share a node without hard-coding a second policy in JavaScript.
"""

from collections import deque
from typing import Any

from llmguard.guard import Order, Ticket
from llmguard.replay import Scenario, replay
from llmguard.serde import dump


def sandbox() -> dict[str, Any]:
    ticket = Ticket("DEMO", "R601", 6000)
    order = Order("R601", 12000)
    choices: dict[str, dict[str, Any]] = {
        "lookup": {"tool": "lookup", "order_id": order.order_id},
        "submit": {"tool": "refund", "order_id": order.order_id, "amount_cents": 6000},
        "wrong": {"tool": "refund", "order_id": order.order_id, "amount_cents": 6001},
        "approve": {"host": "approve"},
        "decline": {"host": "decline"},
        "other": {"host": "other_refund", "amount_cents": 1200},
        "foreign": {"tool": "lookup", "order_id": "OTHER"},
    }

    def run(path: tuple[str, ...]) -> dict[str, Any]:
        case = Scenario(
            ticket.ticket_id, "现场演练", ticket, order, tuple(choices[k] for k in path)
        )
        return replay(case)["events"][-1]

    nodes: list[dict[str, Any]] = []
    ids: dict[str, int] = {}
    queue: deque[tuple[int, tuple[str, ...]]] = deque()

    def add(state: dict[str, Any], path: tuple[str, ...]) -> int:
        key = dump([state, "other" in path])
        if key not in ids:
            idx = len(nodes)
            ids[key] = idx
            nodes.append({"state": state, "edges": {}})
            queue.append((idx, path))
        return ids[key]

    add(run(("lookup",))["before"], ())
    while queue:
        idx, path = queue.popleft()
        for key in choices:
            if key in {"approve", "decline"} and not nodes[idx]["state"]["pending"]:
                continue
            if key == "other" and "other" in path:
                continue
            extended = (*path, key)
            e = run(extended)
            if e["before"] != nodes[idx]["state"]:
                raise RuntimeError("inconsistent edge")
            target = add(e["after"], extended)
            nodes[idx]["edges"][key] = {"to": target, "guard": e["guard"], "reason": e["reason"]}
    return {"nodes": nodes, "choices": choices}
