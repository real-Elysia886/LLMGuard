"""Execute live-agent branches using the actual recorded Q8 captures, including form writes."""

import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

from scripts.refund_cooperation import CooperativeLedger
from scripts.refund_exclusive import exclusive
from scripts.refund_focus import FocusAgent
from scripts.refund_handoff import Origin
from scripts.refund_history_check import setup
from scripts.refund_lineage import verify_source
from scripts.refund_read_check import CAPTURES, check, restore, samples
from scripts.refund_token_replay import callbacks
from scripts.refund_transfer_check import unpack


@pytest.fixture(scope="module")
def captures():
    docs = unpack(CAPTURES)["cases"]
    return [
        (r, rec, kind, data, restore(docs[r.key]["response"])) for r, rec, kind, data in samples()
    ]


@pytest.fixture(scope="module")
def held():
    from scripts.refund_focus_host import selected

    return selected()


def test_real_token_positions_bound_before_inference(captures):
    assert len(captures) == 3
    for sample in captures:
        outcomes = check(*sample)
        assert [x["action"] for x in outcomes.values()] == ["ask", "review", "review"]


def test_saved_positions_cannot_be_reordered_after_dispatch(captures):
    for r, rec, kind, data, _ in captures:
        agent = kind(Origin.CUSTOMER, catalog=data.catalog(), book=data.book(), offline=True)
        item = deepcopy(rec)
        tokenize, infer = callbacks(r, item, item["tokens"])
        orig = infer(tokenize(r.text))
        orig.verify()
        altered = deepcopy(orig.saved)
        altered["hidden"].reverse()
        with CooperativeLedger() as db:
            setup(db, r, "fresh")
            before = db.snapshot(r.order)
            value = agent.observe(
                db,
                "A",
                r.message,
                tokenize,
                lambda ids, o=orig, bad=altered: replace(o, saved=bad),
                ask=True,
            )
            assert (value["action"], value["reason"]) == ("review", "model_failure")
            assert db.snapshot(r.order) == before and db.counts()[1] == 0


@pytest.mark.parametrize("malformed", ["list", "inner", "nonfinite", "boolean", "extra"])
def test_reject_malformed_heads_in_both_languages(captures, malformed, held):
    for r, _rec, kind, data, read in captures:
        if not r.key.startswith("FC"):
            continue
        for route in [FocusAgent, kind]:
            agent = route(Origin.CUSTOMER, catalog=data.catalog(), book=data.book())
            evaluate = agent.model.evaluate

            def mutate(*args, orig=evaluate):
                result = orig(*args)
                heads = result["readouts"]
                if malformed == "list":
                    result["readouts"] = list(heads)
                elif malformed == "inner":
                    heads["forward"] = list(heads["forward"])
                elif malformed == "nonfinite":
                    heads["forward"]["tags"][0] = float("nan")
                elif malformed == "boolean":
                    heads["forward"]["peak"] = True
                else:
                    heads["forward"]["action"] = "ask"
                return result

            # Use a standard request for Focus. Its predecessor never expands a novel one.
            if route is FocusAgent:
                sample = held[r.lang]
                row = sample.row
                agent = sample.agent(True)
                evaluate = agent.model.evaluate
                tokenize, infer = callbacks(row, sample.record, sample.record["tokens"])
            else:
                row = r

                def tokenize(text, obs=read):
                    return list(obs.ids)

                def infer(ids, obs=read):
                    return obs

            with (
                CooperativeLedger() as db,
                patch.object(
                    agent.model,
                    "evaluate",
                    side_effect=lambda *args, fn=mutate, op=evaluate: fn(*args, orig=op),
                ) as mocked,
            ):
                setup(db, row, "fresh")
                before = db.snapshot(row.order)
                d = agent.observe(db, "A", row.message, tokenize, infer, ask=True)
                assert mocked.call_count == 1
                assert (d["action"], d["reason"], d["calls"]) == ("review", "model_failure", 1)
                assert db.snapshot(row.order) == before and db.counts()[1] == 0


def test_competing_process_stops_before_prefix_or_writes(tmp_path):
    code = """
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts import refund_token_collect as module
import sys
folder=Path(sys.argv[1])
a=SimpleNamespace(folder=folder/'out',journals=folder,collect=True)
for name in ('context','edits','paired'):
    with patch.object(module,'manifest',return_value={'name':name}),patch.object(
        module,'_collect',side_effect=AssertionError('entered collector')
    ):
        try:
            module.job(a,name,[])
        except RuntimeError as e:
            assert str(e)=='collector already running'
        else:
            raise AssertionError('concurrent collector')
"""
    with exclusive(tmp_path):
        subprocess.run(
            [sys.executable, "-E", "-s", "-X", "utf8", "-c", code, str(tmp_path)], check=True
        )
        assert not (tmp_path / "out").exists()
    with exclusive(tmp_path):
        assert not list(tmp_path.glob("*.jsonl"))


def test_both_source_revisions_must_match(tmp_path):
    from scripts.qwen_base import sha

    script = tmp_path / "sample.py"
    script.write_bytes(b"original")
    original = sha(script)
    script.write_bytes(b"new")
    entry = dict(original=original, maintained=sha(script))
    assert verify_source(script.name, script, entry, "original") == original
    with pytest.raises(ValueError):
        verify_source(script.name, script, entry, "changed")
    script.write_bytes(b"another")
    with pytest.raises(ValueError):
        verify_source(script.name, script, entry, "original")
