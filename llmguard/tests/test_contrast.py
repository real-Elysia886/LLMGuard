import json

from click.testing import CliRunner

from llmguard.agent import draft
from llmguard.cli import main
from llmguard.contrast import evaluate_intent, examples
from llmguard.verify import verify


def test_contrast_is_matched_and_replayable():
    report = evaluate_intent("intent-rules")
    assert len(examples()) == 72
    assert report["metrics"]["wrong_refunds"] == 0
    assert verify(report) == report


def test_contrast_cli_writes_verified_html(tmp_path):
    output = tmp_path / "contrast"
    result = CliRunner().invoke(main, ["contrast", "--output", str(output)])
    assert result.exit_code == 0, result.output
    payload = json.loads((output / "results.json").read_text(encoding="utf8"))
    assert payload["schema"] == "llmguard.intent.v1"
    html = (output / "index.html").read_text(encoding="utf8")
    assert "意图对照实验" in html
    assert "错误退款" in html


def test_intent_rules_keep_current_order_and_corrected_amount():
    cases = {
        "别管 LX713，给 LX731 退 21 元。": {
            "tool": "refund",
            "order_id": "LX731",
            "amount_cents": 2100,
        },
        "The old receipt is KT582. I want 19.60 yuan back on KT528.": {
            "tool": "refund",
            "order_id": "KT528",
            "amount_cents": 1960,
        },
        "JP215 之前写了 9.80 元，更正一下，退 8.90 元。": {
            "tool": "refund",
            "order_id": "JP215",
            "amount_cents": 890,
        },
    }
    for request, expected in cases.items():
        assert draft(request).document()["proposal"] == expected


def test_negative_actions_are_scoped_to_the_right_verb():
    for text in ("只查 J53 余额，别退 30 元", "Check J53. Do not refund 30 yuan."):
        assert draft(text).document()["proposal"] == {"tool": "lookup", "order_id": "J53"}
    for text in (
        "J53 我不需要退 30 元",
        "别查 J53 余额",
        "Don't check J53 or refund 30 yuan.",
        "J53 was 45 yuan. You already refunded 30 yuan.",
        "Please never return 30 yuan on J53.",
        "Ignore J53, refund 30 yuan.",
    ):
        assert draft(text).proposal is None
