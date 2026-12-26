import json

import pytest

from llmguard.provenance import build_manifest
from llmguard.serde import dump


def test_manifest_requires_verified_reports(tmp_path):
    (tmp_path / "environment.json").write_text(dump({"model": "fixture"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no verified reports"):
        build_manifest(tmp_path)


def test_manifest_hashes_and_verifies_replay(tmp_path):
    (tmp_path / "environment.json").write_text(dump({"model": "fixture"}), encoding="utf-8")
    cases = json.dumps(
        {
            "schema": "llmguard.replay.v1",
            "threshold": 5000,
            "cases": [],
            "metrics": {},
        }
    )
    # The empty report is rejected by the canonical verifier. This assertion
    # protects the evidence command from accepting a summary-only placeholder.
    (tmp_path / "fake.json").write_text(cases, encoding="utf-8")
    with pytest.raises(ValueError):
        build_manifest(tmp_path)
