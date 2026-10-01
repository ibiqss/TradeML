import copy
import json
from pathlib import Path

import pytest

from analysis.strategy_factory.discovery_contracts import (
    DISCOVERY_SCHEMA_VERSION,
    DiscoveryState,
    build_discovery_manifest,
    proposal_content_hash,
    proposal_signature,
    transition_proposal,
    validate_discovery_proposal,
    validate_quarantine_path,
    validate_state_transition,
    write_discovery_manifest,
)
from analysis.strategy_factory.research_contracts import canonical_payload_sha256


def _proposal() -> dict:
    return {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "proposal_id": "disc_cross_asset_pressure_v1",
        "campaign_id": "discovery_pilot_1h_v1",
        "state": DiscoveryState.DISCOVERY_PROPOSAL.value,
        "title": "Cross-asset pressure release",
        "family": "cross_asset_pressure_release",
        "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "timeframe": "1h",
        "mechanism_hypothesis": "A leading asset pressure release precedes target residual movement.",
        "novelty_type": "new_relationship",
        "novelty_claim": "Introduces a target-excluded cross-asset residual relationship.",
        "novelty_source": "BTC/ETH/SOL synchronized closed-candle relationship",
        "distinct_failure_mode": "The residual signal disappears when leadership is not persistent.",
        "feature_specs": [
            {
                "feature_id": "lead_target_residual_v1",
                "inputs": ["BTC_1H_OHLCV", "ETH_1H_OHLCV", "SOL_1H_OHLCV"],
                "operators": ["lag", "difference", "rolling_zscore", "cross_asset_residual"],
                "lookback_bars": [4, 8, 16],
                "availability": "closed_1h_candle",
                "missingness": "fail_closed",
                "fit_scope": "train_only",
                "target_exclusion": True,
                "expected_role": "pressure",
            }
        ],
        "mechanism_graph": {
            "nodes": [
                {"id": "pressure", "kind": "feature", "ref": "lead_target_residual_v1"},
                {"id": "release", "kind": "state_transition", "ref": "residual_reclaim"},
            ],
            "edges": [{"from": "pressure", "to": "release", "relation": "precedes"}],
            "side": "LONG_OR_SHORT",
            "threshold": {"residual_z": 1.5},
        },
        "expected_forward_behavior": {"direction": "target_residual_continuation", "horizons": [1, 4, 8]},
        "falsification_tests": ["matched_null", "shifted_control", "lead_lag_reversal"],
        "kill_criteria": {"global": "no_cost_adjusted_edge_or_null_lift"},
        "required_data": ["BTC_1H_OHLCV", "ETH_1H_OHLCV", "SOL_1H_OHLCV", "FEATURE_LAYER"],
        "research_budget": {"max_proposals": 12, "max_refinements": 2, "max_feature_templates": 3},
        "lineage": {
            "data_snapshot_id": "common_730d_1h_20260822",
            "feature_registry_hash": "feature-registry-v1",
            "evaluator_contract_hash": "evaluator-v1",
            "cost_model_hash": "cost-v1",
            "execution_profile_hash": "execution-1h-next-open-v1",
        },
        "split_manifest": {
            "development_end": "2025-05-01T00:00:00Z",
            "selection_end": "2025-09-01T00:00:00Z",
            "holdout_start": "2025-09-02T08:00:00Z",
            "holdout_end": "2026-08-22T00:00:00Z",
            "embargo": "32h",
        },
        "holdout_policy": {
            "discovery_access": False,
            "metrics_access": False,
            "one_shot": True,
            "retune_after_release": False,
        },
        "research_only": True,
        "live_eligibility": "LIVE_INELIGIBLE",
    }


def test_valid_declarative_proposal_passes_contract():
    result = validate_discovery_proposal(_proposal())

    assert result.valid is True
    assert result.errors == ()
    assert result.proposal_hash == proposal_content_hash(_proposal())


def test_proposal_rejects_arbitrary_future_or_unknown_feature_operator():
    proposal = _proposal()
    proposal["feature_specs"][0]["operators"] = ["future_return", "rolling_zscore"]

    result = validate_discovery_proposal(proposal)

    assert result.valid is False
    assert "feature_specs[0].unknown_operator:future_return" in result.errors
    assert "feature_specs[0].contains_forbidden_future_token" in result.errors


def test_proposal_rejects_holdout_access_and_non_one_hour_discovery():
    proposal = _proposal()
    proposal["timeframe"] = "5m"
    proposal["holdout_policy"]["metrics_access"] = True

    result = validate_discovery_proposal(proposal)

    assert result.valid is False
    assert "discovery_timeframe_must_be_1h" in result.errors
    assert "holdout_metrics_access_must_be_false" in result.errors


def test_proposal_rejects_forged_state_and_unapproved_5m_input():
    proposal = _proposal()
    proposal["state"] = DiscoveryState.SHADOW_OBSERVATION.value
    proposal["required_data"].append("SOL_5M_OHLCV")
    proposal["feature_specs"][0]["inputs"].append("SOL_5M_OHLCV")

    result = validate_discovery_proposal(proposal)

    assert result.valid is False
    assert "state_not_admissible_for_discovery_input" in result.errors
    assert "unapproved_required_data:SOL_5M_OHLCV" in result.errors
    assert "feature_specs[0].unapproved_input:SOL_5M_OHLCV" in result.errors


def test_malformed_nested_types_fail_closed_without_raising():
    proposal = _proposal()
    proposal["feature_specs"] = 1
    proposal["mechanism_graph"] = 1
    proposal["required_data"] = {"not": "a-list"}

    result = validate_discovery_proposal(proposal)

    assert result.valid is False
    assert "feature_specs_missing_or_invalid" in result.errors
    assert "mechanism_graph_requires_two_nodes" in result.errors
    assert "required_data_missing_or_invalid" in result.errors


def test_split_manifest_rejects_reversed_dates_and_invalid_embargo():
    proposal = _proposal()
    proposal["split_manifest"].update(
        {
            "development_end": "2024-01-01T00:00:00Z",
            "selection_end": "2026-01-01T00:00:00Z",
            "holdout_start": "2025-01-01T00:00:00Z",
            "holdout_end": "2024-01-01T00:00:00Z",
            "embargo": "0h",
        }
    )

    result = validate_discovery_proposal(proposal)

    assert result.valid is False
    assert "split_manifest_holdout_must_have_positive_duration" in result.errors
    assert "split_manifest_embargo_must_be_positive_duration" in result.errors


def test_duplicate_signature_rejects_threshold_only_rename():
    original = _proposal()
    changed = copy.deepcopy(original)
    changed["mechanism_graph"]["threshold"] = {"residual_z": 2.4}
    changed["feature_specs"][0]["lookback_bars"] = [8, 16, 32]

    assert proposal_signature(original) == proposal_signature(changed)
    result = validate_discovery_proposal(changed, existing_signatures=[proposal_signature(original)])

    assert result.valid is False
    assert "duplicate_mechanism_signature" in result.errors


def test_semantic_signature_ignores_feature_identifier_and_graph_order():
    original = _proposal()
    changed = copy.deepcopy(original)
    changed["feature_specs"][0]["feature_id"] = "renamed_feature_v99"
    changed["mechanism_graph"]["nodes"] = list(reversed(changed["mechanism_graph"]["nodes"]))
    changed["mechanism_graph"]["edges"] = list(reversed(changed["mechanism_graph"]["edges"]))

    assert proposal_signature(original) == proposal_signature(changed)


def test_semantic_signature_preserves_graph_topology_but_ignores_unused_data_declaration():
    original = _proposal()
    changed = copy.deepcopy(original)
    changed["mechanism_graph"]["edges"][0]["from"] = "release"
    assert proposal_signature(original) != proposal_signature(changed)

    unused_data = copy.deepcopy(original)
    unused_data["required_data"].append("FUNDING")
    assert proposal_signature(original) == proposal_signature(unused_data)


def test_context_inputs_require_point_in_time_1h_provenance():
    proposal = _proposal()
    proposal["feature_specs"][0]["inputs"].append("FUNDING")
    result = validate_discovery_proposal(proposal)
    assert result.valid is False
    assert "feature_specs[0].context_input_timeframe_must_be_1h" in result.errors
    assert "feature_specs[0].context_point_in_time_must_be_true" in result.errors


def test_malformed_transition_evidence_fails_closed():
    valid, errors = validate_state_transition(
        DiscoveryState.DISCOVERY_PROPOSAL.value,
        DiscoveryState.MECHANISM_REVIEWED.value,
        evidence=["not", "a", "mapping"],
    )
    assert valid is False
    assert "transition_evidence_must_be_mapping" in errors


def test_state_machine_requires_evidence_and_preserves_input():
    proposal = _proposal()
    with pytest.raises(ValueError, match="transition_evidence_missing:contract_valid"):
        transition_proposal(proposal, DiscoveryState.MECHANISM_REVIEWED.value)

    updated = transition_proposal(
        proposal,
        DiscoveryState.MECHANISM_REVIEWED.value,
        evidence={
            "contract_valid": True,
            "novelty_passed": True,
            "evidence_ref": {
                "artifact_id": "diagnostic-1",
                "artifact_hash": "a" * 64,
                "artifact_type": "discovery_diagnostics",
                "authority": "discovery_validator",
            },
        },
    )

    assert proposal["state"] == DiscoveryState.DISCOVERY_PROPOSAL.value
    assert updated["state"] == DiscoveryState.MECHANISM_REVIEWED.value
    assert updated["state_history"][0]["to"] == DiscoveryState.MECHANISM_REVIEWED.value


def test_shadow_transition_requires_parity_and_manual_approval(tmp_path: Path):
    valid, errors = validate_state_transition(
        DiscoveryState.SHADOW_ELIGIBLE.value,
        DiscoveryState.SHADOW_OBSERVATION.value,
        evidence={},
    )
    assert valid is False
    assert "transition_evidence_missing:manual_shadow_approval" in errors

    parity_artifact = tmp_path / "parity.json"
    parity_artifact.write_text("{\"parity\": true}\n", encoding="utf-8")
    from analysis.strategy_factory.research_contracts import file_sha256

    valid, errors = validate_state_transition(
        DiscoveryState.HOLDOUT_UNLOCKED.value,
        DiscoveryState.SHADOW_ELIGIBLE.value,
        evidence={
            "holdout_result_final": True,
            "execution_parity_passed": True,
            "evidence_ref": {
                "artifact_id": "parity-1",
                "artifact_hash": file_sha256(parity_artifact),
                "artifact_path": str(parity_artifact),
                "artifact_type": "holdout_and_parity_report",
                "authority": "canonical_evaluator",
            },
        },
        live_eligibility="LIVE_INELIGIBLE",
        trusted_evidence_roots=[tmp_path],
    )
    assert valid is True
    assert errors == ()


def test_state_transition_rejects_forged_evidence_without_artifact_reference():
    valid, errors = validate_state_transition(
        DiscoveryState.BLUEPRINT_DRAFT.value,
        DiscoveryState.CANONICAL_VALIDATED.value,
        evidence={"canonical_validation_passed": True},
        live_eligibility="LIVE_INELIGIBLE",
    )

    assert valid is False
    assert "transition_evidence_ref_missing" in errors


def test_quarantine_path_rejects_canonical_targets(tmp_path: Path):
    quarantine = tmp_path / "discovery"
    safe = validate_quarantine_path(quarantine / "proposals" / "one.json", quarantine)
    assert safe == (quarantine / "proposals" / "one.json").resolve()

    with pytest.raises(ValueError, match="path_outside_discovery_quarantine"):
        validate_quarantine_path(tmp_path / "blueprints" / "one.json", quarantine)


def test_manifest_is_deterministic_research_only_and_writable_only_in_quarantine(tmp_path: Path):
    proposal = _proposal()
    kwargs = {
        "source_hashes": {"proposal": "a" * 64, "feature": "b" * 64},
        "evaluator_contract_hash": "evaluator-v1",
        "data_snapshot_id": "common_730d_1h_20260822",
        "split_manifest_hash": "split-v1",
        "cost_model_hash": "cost-v1",
        "execution_profile_hash": "execution-v1",
        "feature_registry_hash": "feature-registry-v1",
    }
    first = build_discovery_manifest(proposal, **kwargs)
    second = build_discovery_manifest(proposal, **kwargs)

    assert first == second
    assert first["research_only"] is True
    assert first["live_promotion"] is False
    assert first["strategy_candidate_generation"] is False
    assert first["live_eligibility"] == "LIVE_INELIGIBLE"
    manifest_hash = first["manifest_hash"]
    without_hash = dict(first)
    without_hash.pop("manifest_hash")
    assert manifest_hash == canonical_payload_sha256(without_hash)

    path = write_discovery_manifest(
        tmp_path / "discovery" / "runs" / "manifest.json",
        first,
        quarantine_root=tmp_path / "discovery",
        allow_test_root=True,
    )
    assert json.loads(path.read_text(encoding="utf-8"))["manifest_hash"] == manifest_hash

    with pytest.raises(FileExistsError, match="discovery_manifest_is_immutable"):
        write_discovery_manifest(
            path,
            first,
            quarantine_root=tmp_path / "discovery",
            allow_test_root=True,
        )

    unsafe = dict(first)
    unsafe["live_promotion"] = True
    with pytest.raises(ValueError, match="manifest_safety_flag_invalid:live_promotion"):
        write_discovery_manifest(
            tmp_path / "discovery" / "runs" / "unsafe.json",
            unsafe,
            quarantine_root=tmp_path / "discovery",
            allow_test_root=True,
        )
