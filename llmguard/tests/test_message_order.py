from llmguard.agent import execute, handle_request
from llmguard.audit import reconcile
from llmguard.guard import Order, Ticket
from llmguard.ledger import Ledger


def registered():
    db = Ledger()
    order = Order("M901", 10_000)
    ticket = Ticket("T1", order.order_id, 6_000)
    db.register(ticket, order, require_review=True)
    return db, ticket


def test_follow_up_suspends_authorization_before_old_approval_can_commit():
    db, ticket = registered()
    try:
        first = handle_request(db, ticket.ticket_id, "M901 请退我 60 元。")
        assert first["execution"]["status"] == "approval"
        update = handle_request(db, ticket.ticket_id, "M901 退款申请撤回。", follow_up=True)
        assert update["execution"]["status"] == "suspended"
        assert db.state(ticket.ticket_id).closed
        assert execute(db, ticket.ticket_id)["status"] == "declined"
        audit = reconcile(db, ticket.order_id)
        assert [e["reason"] for e in audit["events"]] == [
            "received",
            "read",
            "approval",
            "suspended",
        ]
        assert audit["receipts"] == []
    finally:
        db.close()


def test_late_follow_up_cannot_remove_a_committed_receipt():
    db, ticket = registered()
    try:
        handle_request(db, ticket.ticket_id, "M901 请退我 60 元。")
        db.resolve(ticket, 0, approve=True)
        assert execute(db, ticket.ticket_id)["status"] == "approved"
        update = handle_request(db, ticket.ticket_id, "撤回 M901 退款。", follow_up=True)
        assert update["execution"]["status"] == "already_committed"
        audit = reconcile(db, ticket.order_id)
        assert audit["receipts"] == [{"ticket": "T1", "revision": 0, "amount_cents": 6000}]
        assert audit["events"][-1]["reason"] == "already_committed"
    finally:
        db.close()


def test_transport_resume_does_not_create_a_second_message_event():
    db, ticket = registered()
    try:
        handle_request(db, ticket.ticket_id, "M901 请退我 60 元。")
        before = db.counts()
        assert execute(db, ticket.ticket_id)["status"] == "approval"
        assert db.counts()[0] == before[0]
    finally:
        db.close()
