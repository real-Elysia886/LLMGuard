"""Open-form and scope regressions for the opt-in study host."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.form_session import FormLedger
from llmguard.guard import Order, Proposal, Ticket
from llmguard.research_host import ResearchWorkbench, handle_request, plan_request, prepare
from llmguard.session import Ledger
from llmguard.verify import verify
from scripts.refund_clarify import decide

ROOT = Ticket("T", "A12", 2000)
CHILD = Ticket("REPLY", "A12", 2000)
ORDER = Order("A12", 10000)


def ask(db):
    db.register(ROOT, ORDER)
    out = handle_request(
        db, "T", "A12 请退款", clarifier=lambda t: decide(t, 1), message_id="first"
    )
    assert out["question_code"] == "amount"
    assert db.counts() == (2, 0)


@pytest.mark.parametrize(
    "text,order,amount,roles",
    [
        ("我想申请退款，编号为 CM103 这单，请退我20元。", "CM103", 2000, ["yuan"]),
        (" A12 请退17元半。", "A12", 1750, ["yuan", "extra_half_yuan"]),
        ("A12 请退17元50分钟内", "A12", 1700, ["yuan", "duration"]),
        ("A12 一半有问题，退款17元", "A12", 1700, ["yuan"]),
        (
            "  Refund a quarter of half of 18 yuan for A12! ",
            "A12",
            225,
            ["yuan", "divisor", "divisor"],
        ),
        ("A12请把24元的四分之一的一半退给我", "A12", 300, ["yuan", "divisor", "divisor"]),
        ("帮我查订单 1342 的余额。商品型号 A12。", "1342", 0, ["order", "context"]),
        (
            "Check the balance of B-132. My previous order was A12.",
            "B-132",
            0,
            ["order", "context"],
        ),
    ],
)
def test_bound_evidence(text, order, amount, roles):
    data = prepare(text).evidence()
    assert [m["role"] for m in data["components"]] == roles
    for m in data["components"] + data["money"]:
        assert m["text"] == text[m["start"] : m["end"]]
    assert plan_request(text).proposal == Proposal("refund" if amount else "lookup", order, amount)
    assert data["bound_amount"] == (amount or None)


@pytest.mark.parametrize(
    "text",
    [
        "我想申请退款，商品编号为 CM103 这单，请退我20元。",
        "我想申请退款，编号为 CM103 这单，请退我20元，算了。",
        "手机型号 CM103 这单，请退我20元。",
        "A12请把3元的四分之一的四分之一退给我",
        "Refund a quarter of a quarter of 3 yuan on A12.",
        "Refund half of half of 8 yuan on A12. Never mind.",
        "A12请退20元半，改天",
        "A12 不退20元",
        "A12 请退我20元，不需要。",
        "A12 一半有问题，退款20元并开发票",
        "A12 请退我20元，先不要",
        "给同事买的礼物，同事说订单 A12 请退款。",
        "I bought this for my colleague who asked for a refund on A12.",
        "给朋友买的书，原题为订单 A12 请退款。",
        "请不要查询订单 A12 的余额。",
    ],
)
def test_no_calls_or_questions_on_held_text(text):
    with FormLedger() as db:
        db.register(ROOT, ORDER)
        out = handle_request(db, "T", text, clarifier=lambda _: pytest.fail("unexpected reader"))
        assert out["execution"]["next"] == "manual"
        assert not out["execution"]["events"] and db.counts() == (1, 0)


@pytest.mark.parametrize(
    "reply",
    [
        "20元，不需要",
        "20元，改天",
        "20元，不是这单",
        "20元，取消",
        "20 yuan, wrong order",
        "19元",
        "20元和30元",
        "20 yuan, never mind.",
    ],
)
def test_withdrawal_or_mismatch_consumes_the_form(reply):
    with FormLedger() as db:
        ask(db)
        a = db.review_amount("T", reply, lambda _: pytest.fail("no call expected"))
        assert not a.confirm and not a.called and a.reason == "scope"
        assert db.recovery("T")["form"]["phase"] == "retired"
        with pytest.raises(ValueError):
            db.reissue(ROOT, CHILD, 0)
        assert not verify(reconcile(db, "A12"))["receipts"]


@pytest.mark.parametrize("bad", [False, None, 1, "1", {"amount": 20}, TimeoutError()])
def test_bad_or_negative_output_retires_form(bad):
    def read(text):
        assert text == "[sum]"
        if isinstance(bad, Exception):
            raise bad
        return bad

    with FormLedger() as db:
        ask(db)
        result = db.review_amount("T", "20元", read)
        assert not result.confirm and result.called
        assert db.recovery("T")["next"] == "closed"
        with pytest.raises(ValueError):
            db.reissue(ROOT, CHILD, 0)


def test_form_restart_reissue_and_independent_confirmation(tmp_path):
    path = tmp_path / "study.db"
    with FormLedger(path, clock=lambda: 1) as db:
        ask(db)
        assert db.deliver("T", "A12 请退款", False, "first") == "redelivery"
        with pytest.raises(ValueError):
            db.dispatch("T", Proposal("lookup", "A12"))
        assert db.counts() == (2, 0) and db.recovery("T")["next"] == "reissue"
        seen = []
        assert db.review_amount("T", "我要20元。", lambda t: seen.append(t) or True).confirm
        assert seen == ["我要 [sum] 。"] and db.counts() == (2, 0)
    with FormLedger(path, clock=lambda: 2) as db:
        assert db.recovery("T")["form"]["phase"] == "confirm"
        assert not db.review_amount("T", "我要20元。", lambda _: pytest.fail("duplicate")).called
        with pytest.raises(ValueError):
            db.reissue(ROOT, Ticket("ALT", "A12", 2001), 0)
        db.reissue(ROOT, CHILD, 0)
        assert db.recovery("REPLY")["parent"] == "T"
        assert db.recovery("T")["form"]["child"] == "REPLY"
        assert db.recovery("REPLY")["next"] == "receive"
        with pytest.raises(ValueError, match="missing or conflicting draft"):
            execute(db, "REPLY")
        assert db.recovery("REPLY")["saved"] is None
        app = handle_request(db, "REPLY", "A12 请退我20元。")
        assert app["execution"]["next"] == "review"
        db.resolve(CHILD, 0, approve=True)
        assert (
            handle_request(db, "REPLY", "撤回", follow_up=True)["execution"]["status"]
            == "suspended"
        )
        assert execute(db, "REPLY")["status"] == "declined"
        assert not verify(reconcile(db, "A12"))["receipts"]


def test_deadline_is_fixed_and_observed_expiry_is_final(tmp_path):
    path = tmp_path / "deadline.db"
    with FormLedger(path, lifetime=10, clock=lambda: 100) as db:
        ask(db)
        assert db.recovery("T")["form"]["expires"] == 110
    for now in (110, 109):
        with FormLedger(path, clock=lambda now=now: now) as db:
            assert db.recovery("T")["form"]["phase"] == "expired"
            assert db.recovery("T")["next"] == "manual"
            assert not db.review_amount("T", "20元", lambda _: True).called
            with pytest.raises(ValueError):
                db.reissue(ROOT, CHILD, 0)


@pytest.mark.parametrize("action", ["withdraw", "cancel_reply", "retire", "timeout", "competition"])
def test_other_connection_can_close_form_during_inference(tmp_path, action):
    path = tmp_path / "race.db"
    entered, release = Event(), Event()
    now = [11]

    def slow(_):
        entered.set()
        assert release.wait(8)
        return True

    with (
        FormLedger(path, clock=lambda: now[0]) as a,
        FormLedger(path, clock=lambda: now[0]) as b,
        ThreadPoolExecutor(1) as pool,
    ):
        ask(a)
        future = pool.submit(a.review_amount, "T", "20元", slow)
        try:
            assert entered.wait(5)
            assert b.recovery("T")["next"] == "manual"
            assert not b.review_amount("T", "20元", lambda _: True).called
            with pytest.raises(ValueError):
                b.reissue(ROOT, CHILD, 0)
            if action == "withdraw":
                handle_request(b, "T", "撤回", follow_up=True)
            elif action == "cancel_reply":
                assert not b.review_amount("T", "20元，算了", lambda _: True).called
            elif action == "retire":
                b.close_form(ROOT)
            elif action == "timeout":
                now[0] += 900
            else:
                b.register(Ticket("ALT", "A12", 100))
        finally:
            release.set()
        result = future.result(5)
        assert result.called and not result.confirm and result.reason == "stale"
        with pytest.raises(ValueError):
            b.reissue(ROOT, CHILD, 0)
        assert not verify(reconcile(b, "A12"))["receipts"]


@pytest.mark.parametrize("action", ["other", "different_reply", "timeout"])
def test_previously_confirmable_form_can_become_invalid(tmp_path, action):
    path = tmp_path / "later.db"
    with FormLedger(path, clock=lambda: 1, lifetime=3) as a:
        ask(a)
        assert a.review_amount("T", "20元", lambda _: True).confirm
    with FormLedger(path, clock=lambda: 4 if action == "timeout" else 2) as b:
        if action == "other":
            b.register(Ticket("ALT", "A12", 500))
        elif action == "different_reply":
            assert (
                b.review_amount("T", "原价20元", lambda _: pytest.fail("duplicate")).reason
                == "superseded"
            )
        with pytest.raises(ValueError):
            b.reissue(ROOT, CHILD, 0)
    with FormLedger(path, clock=lambda: 1) as c:
        assert c.recovery("T")["next"] in ("manual", "closed")
        with pytest.raises(ValueError):
            c.reissue(ROOT, CHILD, 0)
        assert not verify(reconcile(c, "A12"))["receipts"]


def test_migrate_prior_lineage_without_fabricating_validity(tmp_path):
    path = tmp_path / "prior.db"
    with Ledger(path) as db:
        ask(db)
        db.reissue(ROOT, CHILD, 0)
        db.receive("REPLY")
        db.ask(CHILD, "amount")
    for _ in range(2):
        with FormLedger(path) as db:
            assert db.recovery("T")["form"]["child"] == "REPLY"
            r = db.recovery("REPLY")
            assert r["parent"] == "T" and r["next"] == "manual"
            assert r["form"]["phase"] == "legacy" and r["form"]["expires"] is None
            with pytest.raises(ValueError):
                db.reissue(CHILD, Ticket("NEXT", "A12", 2000), 0)
            assert not verify(reconcile(db, "A12"))["receipts"]


def test_workbench_restores_the_same_form(tmp_path):
    lab = ResearchWorkbench(tmp_path, planner="student")
    r = lab.run(
        dict(action="start", order="A12", paid=10000, authorized=2000, request="A12 请退款。")
    )
    assert r["question"] and r["recovery"]["form"]["phase"] == "open"
    restored = ResearchWorkbench(tmp_path, planner="student").run(dict(action="view", run=r["run"]))
    assert restored["recovery"] == r["recovery"]
    assert (
        lab.run(dict(action="followup", run=r["run"], request="撤回"))["recovery"]["form"]["phase"]
        == "withdrawn"
    )
