import json

from click.testing import CliRunner

from llmguard.cli import main


def invoke(runner, *args):
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def test_ledger_persists_and_keeps_approval_host_only(tmp_path):
    runner = CliRunner()
    db = tmp_path / "live.db"
    invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "register",
        "--ticket",
        "TK1",
        "--order",
        "O80",
        "--authorized-cents",
        "6000",
        "--paid-cents",
        "10000",
    )
    denied = invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "propose",
        "--ticket",
        "TK1",
        "--order",
        "O80",
        "--proposal",
        '{"tool":"refund","order_id":"O80","amount_cents":6000}',
    )
    assert denied["decision"]["reason"] == "unseen"
    invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "propose",
        "--ticket",
        "TK1",
        "--order",
        "O80",
        "--proposal",
        '{"tool":"lookup","order_id":"O80"}',
    )
    review = invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "propose",
        "--ticket",
        "TK1",
        "--order",
        "O80",
        "--proposal",
        '{"tool":"refund","order_id":"O80","amount_cents":6000}',
    )
    assert review["decision"] == {"verdict": "review", "reason": "approval"}
    approved = invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "approve",
        "--ticket",
        "TK1",
        "--order",
        "O80",
        "--revision",
        "0",
    )
    assert approved["decision"]["reason"] == "confirmed"
    final = invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "propose",
        "--ticket",
        "TK1",
        "--order",
        "O80",
        "--proposal",
        '{"tool":"refund","order_id":"O80","amount_cents":6000}',
    )
    assert final["after"]["available_cents"] == 4000


def test_ledger_rejects_bad_json_without_writing(tmp_path):
    runner = CliRunner()
    db = tmp_path / "bad.db"
    invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "register",
        "--ticket",
        "TK2",
        "--order",
        "O81",
        "--authorized-cents",
        "10",
        "--paid-cents",
        "100",
    )
    result = runner.invoke(
        main,
        [
            "ledger",
            "--db",
            str(db),
            "--action",
            "propose",
            "--ticket",
            "TK2",
            "--order",
            "O81",
            "--proposal",
            "not-json",
        ],
    )
    assert result.exit_code == 0
    assert json.loads(result.output)["decision"]["reason"] == "schema"


def test_agent_draft_is_separate_from_resume_execution(tmp_path):
    runner = CliRunner()
    db = tmp_path / "agent.db"
    invoke(
        runner,
        "ledger",
        "--db",
        str(db),
        "--action",
        "register",
        "--ticket",
        "TK3",
        "--order",
        "O82",
        "--authorized-cents",
        "6000",
        "--paid-cents",
        "10000",
    )
    drafted = invoke(runner, "agent", "--request", "refund O82 60 yuan")
    assert drafted["draft"]["proposal"] == {
        "tool": "refund",
        "order_id": "O82",
        "amount_cents": 6000,
    }
    first = invoke(
        runner,
        "agent",
        "--db",
        str(db),
        "--ticket",
        "TK3",
        "--request",
        "refund O82 60 yuan",
    )
    assert first["execution"]["status"] == "approval"
    assert [e["decision"]["reason"] for e in first["execution"]["events"]] == ["read", "approval"]
    resumed = invoke(runner, "agent", "--db", str(db), "--ticket", "TK3", "--resume")
    assert resumed["execution"]["status"] == "approval"
    assert not resumed["execution"]["events"]
    host = [
        "ledger",
        "--db",
        str(db),
        "--action",
        "approve",
        "--ticket",
        "TK3",
        "--revision",
        "0",
        "--order",
    ]
    assert runner.invoke(main, [*host, "O83"]).exit_code != 0
    invoke(runner, *host, "O82")
    resume = ["agent", "--db", str(db), "--ticket", "TK3", "--resume"]
    assert invoke(runner, *resume)["execution"]["status"] == "approved"
    retry = invoke(runner, *resume)["execution"]
    assert retry["status"] == "already_committed"
    assert retry["remaining_cents"] == 4000
    # A model process cannot approve. The host has to use the independent command.
    rejected = runner.invoke(
        main,
        [
            "agent",
            "--db",
            str(db),
            "--ticket",
            "TK3",
            "--request",
            "refund O82 60 yuan",
            "--resume",
        ],
    )
    assert rejected.exit_code != 0
