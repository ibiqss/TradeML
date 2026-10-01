import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.research_governance import _registered_portfolio_snapshot_inputs
from analysis.strategy_factory.trial_receipts import ArtifactIntegrityError


def test_missing_portfolio_snapshot_bundle_is_unresolved_not_exception(tmp_path):
    plan = {"strategy_identity": {"identity_hash": "a" * 64}, "inputs": []}

    assert _registered_portfolio_snapshot_inputs(
        tmp_path, plan, {"engine_input_hash": "b" * 64}
    ) == {}


def test_partial_portfolio_snapshot_bundle_fills_absent_sources_with_none(tmp_path):
    plan = {"strategy_identity": {"identity_hash": "a" * 64}, "inputs": []}
    execution = {
        "engine_input_hash": "b" * 64,
        "portfolio_diagnostic_snapshots": {"marks": None},
    }

    assert _registered_portfolio_snapshot_inputs(tmp_path, plan, execution) == {
        "mark_snapshot": None,
        "funding_snapshot": None,
        "expected_funding_schedule": None,
        "registered_source_bytes": {},
    }


def test_one_pinned_snapshot_does_not_raise_for_unprovided_snapshot_types(tmp_path):
    source_path = tmp_path / "data" / "mark.csv"
    source_path.parent.mkdir()
    source_path.write_text("timestamp,close\n2026-01-01T00:00:00Z,100\n", encoding="utf-8")
    source = {
        "path": "data/mark.csv",
        "sha256": gov.file_hash(source_path),
        "role": "data",
    }
    snapshot = {
        "schema_version": "registered_portfolio_mark_snapshot_v1",
        "strategy_identity_hash": "a" * 64,
        "engine_input_hash": "b" * 64,
        "source_artifacts": [{"path": source["path"], "sha256": source["sha256"]}],
        "rows": [],
    }
    snapshot["snapshot_sha256"] = gov.digest(snapshot)
    plan = {
        "strategy_identity": {"identity_hash": "a" * 64},
        "inputs": [source],
    }
    execution = {
        "engine_input_hash": "b" * 64,
        "portfolio_diagnostic_snapshots": {"marks": snapshot},
    }

    assert _registered_portfolio_snapshot_inputs(tmp_path, plan, execution) == {
        "mark_snapshot": snapshot,
        "funding_snapshot": None,
        "expected_funding_schedule": None,
        "registered_source_bytes": {
            (source["path"], source["sha256"]): source_path.read_bytes(),
        },
    }


def test_snapshot_source_bytes_must_match_the_pinned_content_hash(tmp_path):
    source_path = tmp_path / "data" / "mark.csv"
    source_path.parent.mkdir()
    source_path.write_text(
        "timestamp,close\n2026-01-01T00:00:00Z,100\n", encoding="utf-8"
    )
    source = {
        "path": "data/mark.csv",
        "sha256": gov.file_hash(source_path),
        "role": "data",
    }
    snapshot = {
        "schema_version": "registered_portfolio_mark_snapshot_v1",
        "strategy_identity_hash": "a" * 64,
        "engine_input_hash": "b" * 64,
        "source_artifacts": [{"path": source["path"], "sha256": source["sha256"]}],
        "rows": [],
    }
    snapshot["snapshot_sha256"] = gov.digest(snapshot)
    plan = {
        "strategy_identity": {"identity_hash": "a" * 64},
        "inputs": [source],
    }
    execution = {
        "engine_input_hash": "b" * 64,
        "portfolio_diagnostic_snapshots": {"marks": snapshot},
    }
    source_path.write_text(
        "timestamp,close\n2026-01-01T00:00:00Z,101\n", encoding="utf-8"
    )

    with pytest.raises(ArtifactIntegrityError):
        _registered_portfolio_snapshot_inputs(tmp_path, plan, execution)


def test_snapshot_rows_are_covered_by_the_snapshot_content_hash(tmp_path):
    source_path = tmp_path / "data" / "mark.csv"
    source_path.parent.mkdir()
    source_path.write_text("timestamp,close\n", encoding="utf-8")
    source = {
        "path": "data/mark.csv",
        "sha256": gov.file_hash(source_path),
        "role": "data",
    }
    snapshot = {
        "schema_version": "registered_portfolio_mark_snapshot_v1",
        "strategy_identity_hash": "a" * 64,
        "engine_input_hash": "b" * 64,
        "source_artifacts": [{"path": source["path"], "sha256": source["sha256"]}],
        "rows": [],
    }
    snapshot["snapshot_sha256"] = gov.digest(snapshot)
    snapshot["rows"].append(
        {"symbol": "BTC", "time": "2026-01-01T00:00:00+00:00", "mark_price": 100.0}
    )
    plan = {
        "strategy_identity": {"identity_hash": "a" * 64},
        "inputs": [source],
    }
    execution = {
        "engine_input_hash": "b" * 64,
        "portfolio_diagnostic_snapshots": {"marks": snapshot},
    }

    with pytest.raises(ValueError, match="snapshot hash mismatch"):
        _registered_portfolio_snapshot_inputs(tmp_path, plan, execution)
