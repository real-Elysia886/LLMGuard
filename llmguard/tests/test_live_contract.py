"""Maintained entrance regressions. Old experimental planners have separate frozen tests."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from click.testing import CliRunner

from llmguard.agent import execute
from llmguard.audit import reconcile
from llmguard.clarification import ClarificationDecision, encode
from llmguard.cli import main
from llmguard.guard import Order, Proposal, Ticket
from llmguard.live import anchor, handle_request, plan_request
from llmguard.probe import LIVE_PLANNERS, get_readout
from llmguard.session import Ledger
from llmguard.verify import verify
from llmguard.workbench import Workbench

BAD = [
    "A12 请退20元的一半的一半",
    "Refund a quarter of a quarter of 80 yuan for A12",
    "Refund two items and one item at 20 yuan each on A12",
    "A12 请按每件20元退我2件，退我1件",
    "A12 请退4元半",
    "A12 请退4元5分钟内",
    "A12 请退4元左右",
    "A12 请退大约20元",
    "Please refund around 20 yuan on A12.",
    "A12 退20元和一半的税费",
    "商品型号A12，请退我20元。",
    "A12 是手机型号，退我20元。",
    "麻烦查询余额，快递柜编号A12。",
    "A12 是旧单，请给新订单退20元。",
    "I got my 20 yuan back on A12.",
    "谢谢你已经把A12的20元退给我。",
    "A12 请退20元，算啦。",
    "Please refund me 20 yuan on A12. Never mind.",
    "I received 20 yuan back on A12.",
    "A12 我不希望你查询余额",
    "Don’t check A12 balance.",
    "请勿查询 A12 余额。",
    "A12 明天再查余额",
    "A12 余额已确认，谢谢。",
    "如果有异常再查一下 A12 余额。",
    "I checked the balance on A12 yesterday.",
    "A12 谢谢你帮我查询余额。",
    "A12 请退20元并开发票",
    "我没有要退款",
    "Hello",
    "谢谢",
    "Wrong chat.",
    "For ZX2001, the parking pass guide has a refund section.",
]


@pytest.mark.parametrize("mode", LIVE_PLANNERS)
def test_shared_gate_precedes_every_readout(mode):
    for text in BAD:
        gate = get_readout("intent-" + mode) if mode != "focus" else None
        assert plan_request(text, readout=gate).proposal is None, text
        assert gate is None or gate.route == "unused", (text, mode)
    for text in ("A12 不要退款，只查余额。", "Check A12 balance.", "A12 余额还有多少？"):
        gate = get_readout("intent-" + mode) if mode != "focus" else None
        assert plan_request(text, readout=gate).proposal == Proposal("lookup", "A12")


@pytest.mark.parametrize("authorized", [0, 1000, 2000])
def test_no_questions_or_writes_when_refusal_or_amount_is_unresolved(authorized):
    for text in BAD:
        with Ledger() as db:
            db.register(Ticket("T", "A12", authorized), Order("A12", 10000))
            out = handle_request(db, "T", text, readout=get_readout("intent-student"))
            assert out["execution"]["status"] == "defer", text
            assert db.counts() == (1, 0) and not db.state("T").closed


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("A12 请退20元的一半", 1000),
        ("Refund a quarter of 80 yuan on A12", 2000),
        ("A12请退4元5分", 405),
        ("A12请退4.50元", 450),
        ("A12 请按每件4元退我2件", 800),
        ("A12 请退我20元。", 2000),
    ],
)
def test_exact_amounts(text, amount):
    assert plan_request(text).proposal == Proposal("refund", "A12", amount)


@pytest.mark.parametrize(
    ("text", "order", "amount"),
    [
        ("AB_12 请退我20元", "AB_12", 2000),
        ("12345 请退我20元", "12345", 2000),
        ("Please refund 20 yuan on A1", "A1", 2000),
        ("Check the balance of AB_12", "AB_12", 0),
        ("A12 是旧单，AB_12 请退我20元", "AB_12", 2000),
    ],
)
def test_host_valid_order_ids_are_bound_by_action_context(text, order, amount):
    draft = plan_request(text)
    assert draft.proposal == Proposal("lookup" if not amount else "refund", order, amount)


@pytest.mark.parametrize(
    "text",
    [
        "编号为 CM103 这单，请退我20元。",
        "编号为CM103的订单请退20元。",
        "请把编号为 CM103 的订单退20元。",
    ],
)
def test_generic_current_order_phrase_is_bound_before_planning(text):
    from llmguard.study_host import plan_request as candidate

    draft = candidate(text)
    assert plan_request(text).proposal is None  # Historical instrument.
    assert draft.proposal == Proposal("refund", "CM103", 2000)
    assert draft.reason == "host_exact_request"


@pytest.mark.parametrize(
    "text",
    [
        "商品编号 CM103，请退20元。",
        "型号编号 CM103 这单请退20元。",
        "柜号 CM103，请退20元。",
    ],
)
def test_non_order_number_is_not_promoted_by_current_order_phrase(text):
    from llmguard.study_host import plan_request as candidate

    draft = candidate(text)
    assert draft.proposal is None
    assert draft.reason == "order_scope"


def test_host_id_shape_without_action_is_not_an_order():
    assert plan_request("AB_12").proposal is None


def test_background_does_not_scale_explicit_amount():
    for mode in ("student", "hybrid", "focus"):
        for body in (
            "A12 伞骨断了一半，请退我20元。",
            "The item broke in half. Please refund 20 yuan on A12.",
            "A12 15%的屏幕坏了，退我20元。",
            "A12 的盘子碎成三块，请退20元。",
        ):
            d = plan_request(
                body, readout=get_readout("intent-" + mode) if mode != "focus" else None
            )
            assert d.proposal is None or d.proposal == Proposal("refund", "A12", 2000)


@pytest.mark.parametrize(
    "text",
    [
        "A12 查余额并退20元",
        "A12 退款状态，退20元",
        "A12 退款20元，查状态",
        "A12 查一下退款进度并退款",
        "A12 请退款，然后查余额",
        "Check the balance and refund 20 yuan on A12.",
        "Refund 20 yuan, then check the balance for A12.",
    ],
)
def test_mixed_read_and_refund_never_runs_either_tool(text):
    draft = plan_request(text)
    assert draft.proposal is None and draft.reason == "mixed_request"
    with Ledger() as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 10000))
        result = handle_request(db, "T", text, readout=get_readout("intent-student"))
        assert result["execution"]["status"] == "defer"
        assert result["draft"]["reason"] == "mixed_request"
        assert db.counts() == (1, 0)


@pytest.mark.parametrize(
    "text",
    [
        "A12 退款进度？",
        "A12 这笔退款到哪一步了？",
        "A12 退款到账了吗？",
        "How far along is my refund on A12?",
        "Where is the refund on A12?",
        "A12 退款状态怎么样？",
        "A12 退款进度",
        "A12 退款状态",
        "Check the refund status for A12.",
        "A12 refund status",
        "What is the progress of my refund on A12?",
    ],
)
def test_refund_status_is_a_read_request(text):
    draft = plan_request(text)
    assert draft.proposal == Proposal("lookup", "A12")
    with Ledger() as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 10000))
        result = handle_request(db, "T", text)
        assert result["execution"]["status"] == "read"
        assert db.counts() == (2, 0)


@pytest.mark.parametrize(
    "text",
    ["请查B99的余额", "Check the balance of B99", "B99 请退20元"],
)
def test_candidate_for_another_order_is_held_before_dispatch(text):
    with Ledger() as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 10000))
        result = handle_request(db, "T", text)
        assert result["held"] == "host_scope"
        assert result["execution"]["status"] == "defer"
        assert db.counts() == (1, 0)


@pytest.mark.parametrize("text", ["AB_12 请退我20元", "Check the balance of AB_12"])
def test_host_valid_but_wrong_order_id_is_still_held(text):
    with Ledger() as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 10000))
        result = handle_request(db, "T", text)
        assert result["held"] == "host_scope"
        assert result["execution"]["status"] == "defer"
        assert db.counts() == (1, 0)


def test_zero_authorization_cannot_dispatch_explicit_refund():
    with Ledger() as db:
        db.register(Ticket("T", "A12", 0), Order("A12", 5000))
        result = handle_request(db, "T", "A12 请退20元")
        assert result["held"] == "host_scope"
        assert result["execution"]["status"] == "defer"
        assert db.counts() == (1, 0)


@pytest.mark.parametrize("text", ["A12 查余额并退20元", "A12 请退20元的一半的一半"])
def test_host_held_scope_cannot_become_a_clarification(text):
    def should_not_run(_):
        raise AssertionError("host-held text reached the clarification model")

    with Ledger() as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 5000))
        result = handle_request(db, "T", text, clarifier=should_not_run)
        assert result["execution"]["status"] == "defer"
        assert db.counts() == (1, 0)


@pytest.mark.parametrize("text", ["A12 refund 20 yuan and 30 yuan."])
def test_multiple_amounts_without_correction_are_unresolved(text):
    draft = plan_request(text)
    assert draft.proposal is None and draft.reason == "amount_scope"


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("A12 20元改为30元，请退款", 3000),
        ("A12 原本退20元，现在改为30元退款", 3000),
        ("Please refund 20 yuan instead of 30 yuan on A12.", 2000),
        ("Refund 30 yuan rather than 20 yuan on A12.", 3000),
        ("A12 请退我20元而非30元", 2000),
    ],
)
def test_explicit_old_to_new_correction_is_host_resolved(text, amount):
    draft = plan_request(text)
    assert draft.reason == "corrected_request"
    assert draft.proposal == Proposal("refund", "A12", amount)


@pytest.mark.parametrize(
    "text",
    [
        "A12 20元和30元请退款",
        "A12 refund 20 yuan and 30 yuan",
        "A12 20元改为30元并查余额",
        "A12 请退20元改为30元的一半",
        "A12 请退20元，运费改为30元",
        "A12 退款条款将20元改为30元",
        "A12 请退20元改为30元5",
        "A12 退款20元改为30元可以吗？",
    ],
)
def test_correction_parser_rejects_non_unique_scope(text):
    draft = plan_request(text)
    assert draft.proposal is None
    assert draft.reason in {"amount_scope", "mixed_request"}


def test_order_alias_is_not_an_intent_or_a_model_input():
    for raw in (
        "AB_12 退款条款的上限为20元。",
        "AB_12 是旧单，AB_12 请退20元",
        "A12 是商品型号，AB_12 请退20元",
        "A12 请退20元，AB_12 是旧单",
    ):
        assert plan_request(raw).proposal is None
    seen = []
    with Ledger() as db:
        db.register(Ticket("T", "AB_12", 2000), Order("AB_12", 5000))
        handle_request(
            db,
            "T",
            "A12 是旧单，AB_12 请退款",
            clarifier=lambda t: seen.append(t) or encode(ClarificationDecision(None)),
        )
        assert seen == ["[id] 请退款"]


def test_reverse_correction_never_uses_obsolete_authorized_amount():
    with Ledger() as db:
        db.register(Ticket("T", "A12", 3000), Order("A12", 5000))
        r = handle_request(db, "T", "Please refund 20 yuan instead of 30 yuan on A12.")
        assert r["held"] == "host_scope"
        assert db.counts() == (1, 0)


def test_duplicate_delivery_separate_connections_and_real_followup(tmp_path):
    path = tmp_path / "run.db"
    with Ledger(path) as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 10000))
    barrier = Barrier(4, timeout=10)

    def run(_):
        with Ledger(path) as worker:
            barrier.wait()
            return handle_request(worker, "T", "A12 请退我20元。", message_id="same")["execution"][
                "status"
            ]

    with ThreadPoolExecutor(4) as pool:
        assert sorted(pool.map(run, range(4))) == ["approval"] + ["redelivery"] * 3
    with Ledger(path) as db:
        assert db.counts() == (3, 0)
        db.resolve(db.state("T").ticket, 0, approve=True)
        with pytest.raises(ValueError):
            handle_request(db, "T", "撤回", message_id="same")
        assert db.recovery("T")["next"] == "submit"
        assert (
            handle_request(db, "T", "撤回", message_id="new")["execution"]["status"] == "suspended"
        )
        assert execute(db, "T")["status"] == "declined"
        assert not verify(reconcile(db, "A12"))["receipts"]
    assert "请退我".encode() not in path.read_bytes()


def test_model_form_checks_and_lifecycle(tmp_path):
    ticket, child = Ticket("T", "A12", 2000), Ticket("R", "A12", 2000)
    calls = []

    def predict(visible):
        calls.append(visible)
        return encode(ClarificationDecision("amount", anchor(visible), 0.7))

    with Ledger(tmp_path / "form.db") as db:
        db.register(ticket, Order("A12", 5000))
        result = handle_request(db, "T", "A12 请退款。", clarifier=predict)
        assert result["question_code"] == "amount" and "[id]" in calls[0]
        for proposal in (
            Proposal("invalid"),
            Proposal("lookup", "A12"),
            Proposal("refund", "A12", 2000),
        ):
            with pytest.raises(ValueError):
                db.dispatch("T", proposal)
        assert db.recovery("T")["next"] == "reissue" and db.counts() == (2, 0)
        db.reissue(ticket, child, 0)
        again = handle_request(db, "R", "A12 请退款。", clarifier=predict)
        assert len(calls) == 2 and again["execution"]["status"] == "clarification"
        assert not verify(reconcile(db, "A12"))["receipts"]


def test_clarification_chain_has_a_host_owned_round_limit():
    def predict(visible):
        return encode(ClarificationDecision("amount", anchor(visible), 0.8))

    with Ledger() as db:
        first = Ticket("T0", "A12", 2000)
        db.register(first, Order("A12", 5000))
        assert (
            handle_request(db, "T0", "A12 请退款", clarifier=predict)["execution"]["status"]
            == "clarification"
        )
        second = Ticket("T1", "A12", 2000)
        db.reissue(first, second, 0)
        assert (
            handle_request(db, "T1", "A12 请退款", clarifier=predict)["execution"]["status"]
            == "clarification"
        )
        third = Ticket("T2", "A12", 2000)
        db.reissue(second, third, 0)
        stopped = handle_request(db, "T2", "A12 请退款", clarifier=predict)
        assert stopped["execution"]["status"] == "defer"
        assert stopped["execution"]["next"] == "manual"
        assert db.recovery("T2")["clarification_remaining"] == 0
        assert db.recovery("T2")["next"] == "manual"
        with pytest.raises(ValueError):
            db.reissue(third, Ticket("T3", "A12", 2000), 0)


def test_v04_reissued_grants_do_not_gain_two_more_questions(tmp_path):
    from llmguard.ledger import Ledger as Original

    path = tmp_path / "old.db"
    chain = [Ticket("G" + str(i), "A12", 2000) for i in range(3)]
    with Original(path) as old:
        old.register(chain[0], Order("A12", 5000))
        for parent, child in zip(chain[:-1], chain[1:], strict=True):
            old.receive(parent.ticket_id)
            old.ask(parent, "amount")
            old.reissue(parent, child, 0)
    with Ledger(path) as db:
        assert db.recovery("G2")["clarification_remaining"] == 0
        db.receive("G2")
        with pytest.raises(ValueError):
            db.ask(chain[2], "amount")
        assert not verify(reconcile(db, "A12"))["receipts"]


def test_workbench_reopens_second_form_and_uses_latest_grant(tmp_path):
    def run(**kw):
        out = Workbench(tmp_path, planner="student").run(kw)
        verify(out["audit"])
        return out

    raw = "PX903 请退款。"
    result = run(action="start", order="PX903", paid=10000, authorized=6000, request=raw)
    key = result["run"]
    for current, child in (("MAIN", "REPLY"), ("REPLY", "REPLY2")):
        assert result["ticket"] == current and result["question"]
        assert result["recovery"]["next"] == "reissue"
        run(action="reissue", run=key, ticket=current, revision=0, authorized=2000)
        restored = run(action="view", run=key)
        assert restored["ticket"] == child and restored["awaiting_request"]
        result = run(action="plan", run=key, ticket=child, request=raw)
    assert result["recovery"]["next"] == "manual" and not result["question"]
    assert not result["audit"]["receipts"]


@pytest.mark.parametrize(
    "bad",
    [
        '{"reason":"amount","confidence":null,"evidence":null}',
        '{"reason":"amount","confidence":true,"evidence":[0,3]}',
        '{"reason":"amount","confidence":NaN,"evidence":[0,3]}',
        '{"reason":"amount","confidence":1,"evidence":[0,300]}',
        '{"reason":"request","confidence":1,"evidence":[5,7]}',
        '{"reason":"amount","confidence":1,"evidence":[0,1]}',
        '{"reason":"amount","reason":"amount","confidence":1,"evidence":[5,7]}',
        '{"reason":"amount","confidence":1,"evidence":[5,7],"tool":"refund"}',
    ],
)
def test_invalid_suggestion_never_asks(bad):
    with Ledger() as db:
        db.register(Ticket("T", "A12", 2000), Order("A12", 5000))
        r = handle_request(db, "T", "A12 请退款。", clarifier=lambda _: bad)
        assert r["held"] == "invalid_suggestion" and db.counts() == (1, 0)


def test_ask_observes_even_a_transient_conflict_on_other_connection(tmp_path):
    path = tmp_path / "transient.db"
    with Ledger(path) as db, Ledger(path) as worker:
        db.register(Ticket("T", "A12", 2000), Order("A12", 5000))

        def reader(text):
            other = Ticket("S", "A12", 1000)
            worker.register(other)
            worker.revoke(other)
            return encode(ClarificationDecision("amount", anchor(text), 0.8))

        out = handle_request(db, "T", "A12 请退款。", clarifier=reader)
        assert out["held"] == "stale_or_ineligible"
        assert not db.state("T").closed and db.counts() == (2, 0)


def test_zero_grant_cannot_solicit_payment():
    with Ledger() as db:
        db.register(Ticket("T", "A12", 0), Order("A12", 5000))
        out = handle_request(db, "T", "A12 请退款。", readout=get_readout("intent-student"))
        assert out["held"] == "host_scope" and db.counts() == (1, 0)


def test_cli_wrong_weights_after_intake_and_recovery(tmp_path):
    path = tmp_path / "fault.db"
    with Ledger(path) as db:
        db.register(Ticket("T", "GJ430", 1320), Order("GJ430", 5000))
    runner = CliRunner()
    args = ["agent", "--db", str(path), "--ticket", "T"]
    result = runner.invoke(
        main,
        [
            *args,
            "--planner",
            "hybrid",
            "--server",
            __file__,
            "--weights",
            __file__,
            "--request",
            "GJ430 送来的伞撑不开。麻烦退回 13.20 元。",
        ],
    )
    assert result.exit_code == 4, result.output
    r = json.loads(result.output)
    assert r["draft"]["reason"] == "provider_error" and r["execution"]["received"]
    assert r["execution"]["saved"] is None and r["execution"]["next"] == "manual"
    resume = json.loads(runner.invoke(main, [*args, "--resume"]).output)
    assert resume["execution"]["status"] == "no_draft"


@pytest.mark.parametrize("text", ["", "   ", "撤" * 2049])
def test_rejected_withdrawal_explicitly_preserves_approval(tmp_path, text):
    lab = Workbench(tmp_path)
    run = lab.run(
        dict(action="start", order="A12", authorized=2000, paid=10000, request="A12 退20元")
    )["run"]
    lab.run(dict(action="approve", run=run, revision=0))
    view = lab.run(dict(action="followup", run=run, request=text))
    assert view["status"] == "rejected_message" and view["approved"]
    assert view["target"] == view["ticket"] == "MAIN" and view["recovery"]["next"] == "submit"
    assert not view["audit"]["receipts"]


def test_resume_distinguishes_saved_drafts_and_unplanned_text(tmp_path):
    for tool in (None, "lookup", "refund"):
        lab = Workbench(tmp_path)
        key = lab.run(dict(action="begin", order="A12", authorized=2000, paid=10000))["run"]
        with Ledger(tmp_path / (key + ".db")) as db:
            db.receive("MAIN")
            if tool:
                db.checkpoint("MAIN", Proposal(tool, "A12", 2000 if tool == "refund" else 0))
        restored = lab.run(dict(action="view", run=key))
        assert restored["recovery"]["saved"] == tool
        assert restored["recovery"]["next"] == ("resume" if tool else "manual")
        assert len(restored["audit"]["grants"]) == 1
        if tool:
            res = lab.run(dict(action="resume", run=key))
            assert res["status"] == ("approval" if tool == "refund" else "read")
