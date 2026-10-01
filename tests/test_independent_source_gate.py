from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from analysis.strategy_factory.independent_source_gate import REQUIRED_EVIDENCE, assess_candidate, build_report


def _candidate() -> dict:
    return {
        "strategy_id": "X",
        "side": "LONG",
        "regime": ["SIDEWAYS_LOWVOL"],
        "timeframe": "1h",
        "source_artifacts": ["analysis/strategy_factory/independent_source_gate.py"],
    }


def _evidence(tmp_path: Path, **overrides: object) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    value = {
        "signal_replay": {
            "status": "PASS",
            "mode": "standalone_raw_reconstruction",
            "used_trade_ledger": False,
            "signal_source": "raw_ohlcv_features",
        },
        "data_lineage": {
            "status": "PASS",
            "independent_data_lineage": True,
            "input_snapshot_hash": "data-hash",
            "feature_snapshot_hash": "feature-hash",
        },
        "execution_replay": {
            "status": "PASS",
            "mode": "independent_bar_replay",
            "used_trade_ledger": False,
            "execution_profile_hash": "profile-hash",
        },
        "risk_sized_replay": {
            "status": "PASS",
            "used_trade_ledger": False,
            "wallet_path": "wallet.csv",
            "position_sizing": "fixed-risk",
            "risk_profile_hash": "risk-hash",
        },
        "stress_replay": {
            "status": "PASS",
            "scenario_id": "stress-1",
            "used_trade_ledger": False,
            "cost_model_hash": "cost-hash",
        },
        "pristine_lockbox": {
            "status": "PASS",
            "locked": True,
            "used_for_selection": False,
            "snapshot_hash": "lockbox-hash",
        },
    }
    proof_fields = {
        "signal_replay": ("raw_input_artifact", "generated_signal_artifact", "comparison"),
        "data_lineage": ("input_snapshot_artifact", "feature_snapshot_artifact", "lineage"),
        "execution_replay": ("raw_input_artifact", "execution_output_artifact", "replay"),
        "risk_sized_replay": ("wallet_artifact", "risk_replay_artifact", "sizing"),
        "stress_replay": ("cost_model_artifact", "stress_replay_artifact", "scenario"),
        "pristine_lockbox": ("snapshot_artifact", "lock_manifest_artifact", "selection_lock"),
    }
    for key, item in value.items():
        artifact = tmp_path / f"{key}.json"
        proof = {}
        for field in proof_fields[key]:
            if field.endswith("_artifact"):
                proof_file = tmp_path / f"{key}_{field}.json"
                content = {"candidate_id": "X", "evidence_type": key, "proof_field": field, "record_count": 250}
                proof_file.write_text(json.dumps({
                    "schema_version": "independent_proof_artifact_v1",
                    "candidate_id": "X",
                    "evidence_type": key,
                    "artifact_role": field,
                    "content": content,
                    "content_sha256": hashlib.sha256(
                        json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest(),
                }, sort_keys=True), encoding="utf-8")
                proof[field] = {
                    "path": str(proof_file),
                    "sha256": hashlib.sha256(proof_file.read_bytes()).hexdigest(),
                    "candidate_id": "X",
                    "artifact_role": field,
                }
            else:
                proof[field] = {
                    "matched_events": 250,
                    "mismatched_events": 0,
                    "extra_events": 0,
                    "missing_events": 0,
                } if key == "signal_replay" else {
                    "input_rows": 1000,
                    "feature_rows": 1000,
                    "input_hash_match": True,
                    "feature_hash_match": True,
                    "input_snapshot_hash": "data-hash",
                    "feature_snapshot_hash": "feature-hash",
                } if key == "data_lineage" else {
                    "bar_count": 1000,
                    "trade_count": 250,
                    "used_trade_ledger": False,
                    "execution_profile_hash": "profile-hash",
                } if key == "execution_replay" else {
                    "trade_count": 250,
                    "sizing_recomputed": True,
                    "risk_profile_hash": "risk-hash",
                } if key == "risk_sized_replay" else {
                    "scenario_id": "stress-1",
                    "trade_count": 250,
                    "costs_applied": True,
                    "net_bps": 100.0,
                    "cost_model_hash": "cost-hash",
                } if key == "stress_replay" else {
                    "locked": True,
                    "used_for_selection": False,
                    "snapshot_hash": "lockbox-hash",
                }
        artifact.write_text(
            json.dumps(
                {
                    "schema_version": "independent_evidence_v1",
                    "evidence_type": key,
                    "status": "PASS",
                    "candidate_id": "X",
                    "proof": proof,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        item["artifact_path"] = str(artifact)
        item["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    value.update(overrides)
    return value


def test_missing_evidence_blocks_even_when_engines_pass() -> None:
    result = assess_candidate(_candidate(), {"vectorbt": {"status": "PASS"}, "backtrader": {"status": "PASS"}})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert result["legacy_fill_replay_detected"] is True
    assert "signal_replay" in result["failed_checks"]
    assert result["surface_engine_status"]["counted_as_source_independence"] is False


def test_trade_ledger_replay_cannot_pass_as_raw_signal_replay(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    evidence["signal_replay"]["used_trade_ledger"] = True
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_source_file_and_placeholder_hashes_cannot_pass_as_evidence() -> None:
    result = assess_candidate({**_candidate(), "independent_source_validation": {
        "signal_replay": {
            "status": "PASS",
            "mode": "standalone_raw_reconstruction",
            "used_trade_ledger": False,
            "signal_source": "raw_ohlcv_features",
            "artifact_path": "analysis/strategy_factory/independent_source_gate.py",
            "artifact_sha256": hashlib.sha256(
                (Path(__file__).resolve().parents[1] / "analysis" / "strategy_factory" / "independent_source_gate.py").read_bytes()
            ).hexdigest(),
        },
        "data_lineage": {
            "status": "PASS",
            "independent_data_lineage": True,
            "input_snapshot_hash": "data-hash",
            "feature_snapshot_hash": "feature-hash",
        },
        "execution_replay": {
            "status": "PASS",
            "mode": "independent_bar_replay",
            "used_trade_ledger": False,
            "execution_profile_hash": "profile-hash",
        },
        "risk_sized_replay": {
            "status": "PASS",
            "used_trade_ledger": False,
            "wallet_path": "wallet.csv",
            "position_sizing": "fixed-risk",
            "risk_profile_hash": "risk-hash",
        },
        "stress_replay": {
            "status": "PASS",
            "scenario_id": "stress-1",
            "used_trade_ledger": False,
            "cost_model_hash": "cost-hash",
        },
        "pristine_lockbox": {
            "status": "PASS",
            "locked": True,
            "used_for_selection": False,
            "snapshot_hash": "lockbox-hash",
        },
    }})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert set(result["failed_checks"]) == set(REQUIRED_EVIDENCE) - {"source_artifact_integrity"}


def test_tampered_evidence_hash_blocks_without_raising(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    evidence["signal_replay"]["artifact_sha256"] = "0" * 64
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_malformed_or_wrong_type_evidence_blocks_without_raising(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    artifact = Path(evidence["signal_replay"]["artifact_path"])
    artifact.write_text("{not-json", encoding="utf-8")
    evidence["signal_replay"]["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_missing_evidence_artifact_blocks_without_raising(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    missing = tmp_path / "disappeared.json"
    evidence["signal_replay"]["artifact_path"] = str(missing)
    evidence["signal_replay"]["artifact_sha256"] = "f" * 64
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_foreign_proof_artifact_identity_blocks(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    proof_file = Path(evidence["signal_replay"]["artifact_path"])
    payload = json.loads(proof_file.read_text(encoding="utf-8"))
    payload["proof"]["raw_input_artifact"]["candidate_id"] = "OTHER"
    proof_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["signal_replay"]["artifact_sha256"] = hashlib.sha256(proof_file.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_conflicting_envelope_identity_blocks(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    artifact = Path(evidence["signal_replay"]["artifact_path"])
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    payload["strategy_id"] = "OTHER"
    artifact.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["signal_replay"]["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_conflicting_candidate_identity_aliases_block(tmp_path: Path) -> None:
    candidate = _candidate()
    candidate["candidate_id"] = "OTHER"
    result = assess_candidate({**candidate, "independent_source_validation": _evidence(tmp_path)})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "candidate_identity_consistency" in result["failed_checks"]


def test_conflicting_proof_reference_identity_blocks(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    artifact = Path(evidence["signal_replay"]["artifact_path"])
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    payload["proof"]["raw_input_artifact"]["strategy_id"] = "OTHER"
    artifact.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["signal_replay"]["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_empty_proof_result_blocks(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    proof_file = Path(evidence["signal_replay"]["artifact_path"])
    payload = json.loads(proof_file.read_text(encoding="utf-8"))
    payload["proof"]["comparison"] = {}
    proof_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["signal_replay"]["artifact_sha256"] = hashlib.sha256(proof_file.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_failed_signal_comparison_blocks(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    proof_file = Path(evidence["signal_replay"]["artifact_path"])
    payload = json.loads(proof_file.read_text(encoding="utf-8"))
    payload["proof"]["comparison"]["mismatched_events"] = 1
    proof_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["signal_replay"]["artifact_sha256"] = hashlib.sha256(proof_file.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "signal_replay" in result["failed_checks"]


def test_invalid_catalog_blocks_without_raising(tmp_path: Path) -> None:
    catalog = tmp_path / "invalid_catalog.json"
    catalog.write_text("{not-json", encoding="utf-8")
    from analysis.strategy_factory.independent_source_gate import build_report

    result = build_report(catalog, tmp_path / "missing_surface.json")
    assert result["decision"] == "INDEPENDENT_SOURCE_GATE_BLOCKED"
    assert result["candidate_count"] == 0
    assert any("catalog could not be read" in warning for warning in result["warnings"])


def test_machine_readable_identity_bound_evidence_passes_all_required_checks(tmp_path: Path) -> None:
    result = assess_candidate({**_candidate(), "independent_source_validation": _evidence(tmp_path)})
    assert result["status"] == "EVIDENCE_CONTRACT_PASS"
    assert result["evidence_contract_validated"] is True
    assert result["independent_source_validated"] is False
    assert result["independent_source_validation_scope"] == "NOT_ESTABLISHED_BY_STATIC_EVIDENCE"
    assert result["shadow_observation_allowed"] is False
    assert result["failed_checks"] == []
    assert result["live_eligibility"] == "BLOCKED_INDEPENDENT_SOURCE"


def test_invalid_catalog_entry_blocks_even_with_a_valid_candidate(tmp_path: Path) -> None:
    from analysis.strategy_factory.independent_source_gate import build_report

    catalog = tmp_path / "catalog.json"
    valid = _candidate()
    valid["independent_source_validation"] = _evidence(tmp_path / "evidence")
    catalog.write_text(json.dumps({"strategies": [valid, None]}), encoding="utf-8")
    result = build_report(catalog, tmp_path / "missing_surface.json")
    assert result["decision"] == "INDEPENDENT_SOURCE_GATE_BLOCKED"
    assert result["input_validation"]["status"] == "BLOCKED"
    assert "catalog.strategies[1] must be an object" in result["input_validation"]["errors"]


def test_nonfinite_stress_result_blocks(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    proof_file = Path(evidence["stress_replay"]["artifact_path"])
    payload = json.loads(proof_file.read_text(encoding="utf-8"))
    payload["proof"]["scenario"]["net_bps"] = float("nan")
    proof_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["stress_replay"]["artifact_sha256"] = hashlib.sha256(proof_file.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "stress_replay" in result["failed_checks"]


def test_huge_stress_result_blocks_without_overflow(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    proof_file = Path(evidence["stress_replay"]["artifact_path"])
    payload = json.loads(proof_file.read_text(encoding="utf-8"))
    payload["proof"]["scenario"]["net_bps"] = 10**400
    proof_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    evidence["stress_replay"]["artifact_sha256"] = hashlib.sha256(proof_file.read_bytes()).hexdigest()
    result = assess_candidate({**_candidate(), "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "stress_replay" in result["failed_checks"]


def test_blank_source_artifact_is_retained_as_a_blocking_failure(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    candidate = _candidate()
    candidate["source_artifacts"] = [candidate["source_artifacts"][0], None]
    result = assess_candidate({**candidate, "independent_source_validation": evidence})
    assert result["status"] == "BLOCKED_INDEPENDENT_SOURCE"
    assert "source_artifact_integrity" in result["failed_checks"]
    assert result["source_artifact_signatures"][-1]["exists"] is False


def test_surface_path_check_failure_blocks_report(monkeypatch, tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"strategies": [{**_candidate(), "independent_source_validation": _evidence(tmp_path / "evidence")}]}, default=str), encoding="utf-8")
    sentinel = tmp_path / "surface.json"
    path_type = type(sentinel)
    original_exists = path_type.exists

    def raising_exists(path: Path) -> bool:
        if path == sentinel:
            raise RuntimeError("injected surface path failure")
        return original_exists(path)

    monkeypatch.setattr(path_type, "exists", raising_exists)
    result = build_report(catalog, sentinel)
    assert result["decision"] == "INDEPENDENT_SOURCE_GATE_BLOCKED"
    assert result["input_validation"]["status"] == "BLOCKED"
    assert any("surface path check failed" in error for error in result["input_validation"]["errors"])


def test_cli_escapes_lone_surrogate_in_report_and_markdown(monkeypatch, tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "strategies": [{
            "strategy_id": "\ud800",
            "source_artifacts": ["analysis/strategy_factory/independent_source_gate.py"],
        }],
    }), encoding="utf-8")
    output = tmp_path / "report.json"
    markdown = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", [
        "independent_source_gate",
        "--catalog", str(catalog),
        "--surface", str(tmp_path / "missing_surface.json"),
        "--save", str(output),
        "--markdown", str(markdown),
    ])
    from analysis.strategy_factory.independent_source_gate import main

    assert main() == 1
    assert output.is_file()
    assert markdown.is_file()
    assert "\\ud800" in output.read_text(encoding="utf-8")
    assert "\\ud800" in markdown.read_text(encoding="utf-8")
