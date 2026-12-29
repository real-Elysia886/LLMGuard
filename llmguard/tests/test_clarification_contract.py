import pytest

from llmguard.clarification import ClarificationDecision, encode, prompt, schema


def test_clarification_schema_has_only_host_owned_question_fields():
    fields = schema()["properties"]
    assert set(fields) == {"reason", "evidence", "confidence"}
    assert "order_id" not in fields and "amount_cents" not in fields
    assert "tool" not in prompt()


def test_clarification_round_trip():
    decision = ClarificationDecision("amount", (4, 12), 0.75)
    assert ClarificationDecision.decode(encode(decision)) == decision


@pytest.mark.parametrize(
    "raw",
    [
        '{"reason":"amount","evidence":[4,12],"confidence":0.7,"amount_cents":2000}',
        '{"reason":"refund","evidence":[4,12],"confidence":0.7}',
        '{"reason":null,"evidence":[4,12],"confidence":0.7}',
        '{"reason":"intent","evidence":[12,4],"confidence":0.7}',
        '{"reason":"intent","evidence":[0,2049],"confidence":0.7}',
        '{"reason":"intent","evidence":null,"confidence":2}',
    ],
)
def test_invalid_clarification_cannot_cross_host_boundary(raw):
    with pytest.raises(ValueError):
        ClarificationDecision.decode(raw)
