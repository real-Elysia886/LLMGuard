"""The diagnostic must not credit training for requests the model never sees."""

import gzip
import json
from importlib.resources import files

from llmguard.verify import verify
from scripts.adaptation import breakdown


def test_frozen_adaptation_scope():
    data = files("llmguard").joinpath("assets/samples.json.gz").read_bytes()
    report = json.loads(gzip.decompress(data))["unseen-fit05/intent-hybrid.json"]
    stats = breakdown(verify(json.loads(report))["rows"])
    assert stats["routes"] == {
        "unused": {"messages": 92, "correct_refunds": 9, "missed_refunds": 6},
        "lexical": {"messages": 43, "correct_refunds": 13, "missed_refunds": 7},
        "embedding": {"messages": 45, "correct_refunds": 5, "missed_refunds": 20},
    }
    assert (stats["correct_refunds"], stats["refund_requests"]) == (27, 60)
    assert stats["fixed_route_refund_upper_bound"] == 47
    assert stats["wrong_proposals"] == 0


def test_wrong_amount_and_bypassed_rows_are_out_of_scope():
    action = {"tool": "refund", "order_id": "R601", "amount_cents": 1200}
    row = dict(expected=action, match=False, wrong_refund=False, route="embedding")
    rows = [
        dict(row, draft={"options": [dict(action, amount_cents=1201)]}),
        dict(row, route="lexical", draft={"options": [action]}),
        dict(row, draft={"options": []}),
    ]
    assert breakdown(rows)["fixed_route_refund_upper_bound"] == 0
