import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from analysis.strategy_factory.discovery_controller import (
    CampaignSpec,
    run_proposal_only_campaign,
)
from analysis.strategy_factory.discovery_contracts import proposal_signature
from analysis.strategy_factory.research_contracts import canonical_payload_sha256


def _proposal(campaign_id="pilot", proposal_id="proposal-1"):
    split = {
        "development_end": "2025-05-01T00:00:00Z",
        "selection_end": "2025-09-01T00:00:00Z",
        "holdout_start": "2025-09-02T08:00:00Z",
        "holdout_end": "2026-08-22T00:00:00Z",
        "embargo": "32h",
    }
    return {
        "schema_version": "discovery_contract_v1",
        "proposal_id": proposal_id,
        "campaign_id": campaign_id,
        "state": "DISCOVERY_PROPOSAL",
        "title": "Cross asset pressure",
        "family": "cross_asset_pressure",
        "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "timeframe": "1h",
        "mechanism_hypothesis": "Leader pressure release precedes target residual movement.",
        "novelty_type": "new_relationship",
        "novelty_claim": "A target-excluded residual relationship.",
        "novelty_source": "synchronized cross-asset candles",
        "distinct_failure_mode": "No persistence means no continuation.",
        "feature_specs": [
            {
                "feature_id": "residual-v1",
                "inputs": ["BTC_1H_OHLCV", "ETH_1H_OHLCV", "SOL_1H_OHLCV"],
                "operators": ["lag", "difference"],
                "lookback_bars": [4, 8],
                "availability": "closed_1h_candle",
                "missingness": "fail_closed",
                "fit_scope": "train_only",
                "target_exclusion": True,
                "expected_role": "pressure",
            }
        ],
        "mechanism_graph": {
            "nodes": [
                {"id": "pressure", "kind": "feature", "ref": "residual-v1"},
                {"id": "release", "kind": "state_transition", "ref": "reclaim"},
            ],
            "edges": [{"from": "pressure", "to": "release", "relation": "precedes"}],
            "side": "LONG_OR_SHORT",
        },
        "expected_forward_behavior": {"direction": "continuation"},
        "falsification_tests": ["matched_null", "shifted_control"],
        "kill_criteria": {"global": "no edge"},
        "required_data": ["BTC_1H_OHLCV", "ETH_1H_OHLCV", "SOL_1H_OHLCV"],
        "research_budget": {"max_proposals": 12, "max_refinements": 2, "max_feature_templates": 3},
        "lineage": {
            "data_snapshot_id": "data-v1",
            "feature_registry_hash": "features-v1",
            "evaluator_contract_hash": "evaluator-v1",
            "cost_model_hash": "cost-v1",
            "execution_profile_hash": "execution-v1",
        },
        "split_manifest": split,
        "holdout_policy": {
            "discovery_access": False,
            "metrics_access": False,
            "one_shot": True,
            "retune_after_release": False,
        },
        "research_only": True,
        "live_eligibility": "LIVE_INELIGIBLE",
    }


def _campaign(tmp_path: Path, campaign_id="pilot") -> CampaignSpec:
    proposal = _proposal(campaign_id=campaign_id)
    return CampaignSpec(
        campaign_id=campaign_id,
        data_snapshot_id="data-v1",
        split_manifest_hash=canonical_payload_sha256(proposal["split_manifest"]),
        evaluator_contract_hash="evaluator-v1",
        cost_model_hash="cost-v1",
        execution_profile_hash="execution-v1",
        feature_registry_hash="features-v1",
        proposal_root=tmp_path / "discovery" / "proposals",
    )


def _write_proposal(path: Path, proposal: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(proposal, sort_keys=True), encoding="utf-8")


def test_controller_accepts_only_proposal_and_writes_quarantine_manifest(tmp_path: Path):
    campaign = _campaign(tmp_path)
    path = campaign.proposal_root / "proposal-1.json"
    _write_proposal(path, _proposal())

    report = run_proposal_only_campaign([path], campaign, allow_test_root=True)

    assert report["mode"] == "PROPOSAL_ONLY_NO_EVALUATOR"
    assert report["accepted_count"] == 1
    assert report["live_eligibility"] == "LIVE_INELIGIBLE"
    manifest = tmp_path / "discovery" / "manifests" / "proposal-1.manifest.json"
    assert manifest.exists()
    assert not (tmp_path / "blueprints").exists()


def test_controller_rejects_semantic_duplicate_in_same_campaign(tmp_path: Path):
    campaign = _campaign(tmp_path)
    first = campaign.proposal_root / "proposal-1.json"
    second = campaign.proposal_root / "proposal-2.json"
    _write_proposal(first, _proposal(proposal_id="proposal-1"))
    duplicate = _proposal(proposal_id="proposal-2")
    duplicate["feature_specs"][0]["lookback_bars"] = [8, 16]
    _write_proposal(second, duplicate)

    report = run_proposal_only_campaign([first, second], campaign, allow_test_root=True)

    assert report["accepted_count"] == 1
    assert report["rejected_count"] == 1
    assert "duplicate_mechanism_signature" in report["results"][1]["errors"]
    assert proposal_signature(_proposal(proposal_id="proposal-1")) == proposal_signature(duplicate)


def test_controller_rejects_campaign_lineage_mismatch(tmp_path: Path):
    campaign = _campaign(tmp_path)
    path = campaign.proposal_root / "proposal-1.json"
    proposal = _proposal()
    proposal["lineage"]["cost_model_hash"] = "different-cost"
    _write_proposal(path, proposal)

    report = run_proposal_only_campaign([path], campaign, allow_test_root=True)

    assert report["accepted_count"] == 0
    assert "campaign_lineage_mismatch:cost_model_hash" in report["results"][0]["errors"]


def test_controller_rejects_more_than_frozen_campaign_budget(tmp_path: Path):
    campaign = _campaign(tmp_path)
    paths = []
    for index in range(13):
        path = campaign.proposal_root / f"proposal-{index}.json"
        _write_proposal(path, _proposal(proposal_id=f"proposal-{index}"))
        paths.append(path)

    with pytest.raises(ValueError, match="campaign_proposal_budget_exceeded"):
        run_proposal_only_campaign(paths, campaign, allow_test_root=True)


def test_controller_persists_duplicate_and_budget_accounting_across_runs(tmp_path: Path):
    campaign = _campaign(tmp_path)
    first = campaign.proposal_root / "proposal-1.json"
    _write_proposal(first, _proposal(proposal_id="proposal-1"))
    assert run_proposal_only_campaign([first], campaign, allow_test_root=True)["accepted_count"] == 1

    duplicate = campaign.proposal_root / "proposal-2.json"
    duplicate_proposal = _proposal(proposal_id="proposal-2")
    duplicate_proposal["feature_specs"][0]["lookback_bars"] = [8, 16]
    _write_proposal(duplicate, duplicate_proposal)
    report = run_proposal_only_campaign([duplicate], campaign, allow_test_root=True)
    assert report["accepted_count"] == 0
    assert "duplicate_mechanism_signature" in report["results"][0]["errors"]

    budget_campaign = replace(_campaign(tmp_path / "budget", campaign_id="budget"), max_proposals=1)
    budget_first = budget_campaign.proposal_root / "proposal-1.json"
    budget_first_proposal = _proposal(campaign_id="budget", proposal_id="proposal-1")
    budget_first_proposal["research_budget"]["max_proposals"] = 1
    _write_proposal(budget_first, budget_first_proposal)
    assert run_proposal_only_campaign([budget_first], budget_campaign, allow_test_root=True)["accepted_count"] == 1
    unique = budget_campaign.proposal_root / "proposal-3.json"
    unique_proposal = _proposal(campaign_id="budget", proposal_id="proposal-3")
    unique_proposal["research_budget"]["max_proposals"] = 1
    unique_proposal["mechanism_graph"]["side"] = "SHORT"
    _write_proposal(unique, unique_proposal)
    with pytest.raises(ValueError, match="campaign_proposal_budget_exceeded"):
        run_proposal_only_campaign([unique], budget_campaign, allow_test_root=True)

    config_changed_path = campaign.proposal_root / "proposal-3.json"
    config_changed_proposal = _proposal(proposal_id="proposal-3")
    config_changed_proposal["mechanism_graph"]["side"] = "SHORT"
    _write_proposal(config_changed_path, config_changed_proposal)
    with pytest.raises(ValueError, match="campaign_accounting_campaign_config_changed"):
        run_proposal_only_campaign([config_changed_path], replace(campaign, max_proposals=1), allow_test_root=True)


def test_controller_freezes_evaluator_lineage_and_rejects_malformed_symbols(tmp_path: Path):
    campaign = _campaign(tmp_path)
    evaluator_mismatch = campaign.proposal_root / "proposal-1.json"
    proposal = _proposal(proposal_id="proposal-1")
    proposal["lineage"]["evaluator_contract_hash"] = "evaluator-v2"
    _write_proposal(evaluator_mismatch, proposal)
    report = run_proposal_only_campaign([evaluator_mismatch], campaign, allow_test_root=True)
    assert "campaign_lineage_mismatch:evaluator_contract_hash" in report["results"][0]["errors"]

    malformed = campaign.proposal_root / "proposal-2.json"
    malformed_proposal = _proposal(proposal_id="proposal-2")
    malformed_proposal["symbols"] = None
    _write_proposal(malformed, malformed_proposal)
    report = run_proposal_only_campaign([malformed], campaign, allow_test_root=True)
    assert report["results"][0]["status"] == "REJECTED"
    assert "proposal_symbols_must_be_list" in report["results"][0]["errors"]
