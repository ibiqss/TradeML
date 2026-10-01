import json
from pathlib import Path

import pytest

from analysis.strategy_factory.discovery.proposal_builder import (
    MechanismIdea,
    build_discovery_proposal,
    write_discovery_proposal,
)
from analysis.strategy_factory.discovery_contracts import validate_discovery_proposal
from analysis.strategy_factory.discovery_controller import CampaignSpec
from analysis.strategy_factory.research_contracts import canonical_payload_sha256


def _split():
    return {
        "development_end": "2025-05-01T00:00:00Z",
        "selection_end": "2025-09-01T00:00:00Z",
        "holdout_start": "2025-09-02T08:00:00Z",
        "holdout_end": "2026-08-22T00:00:00Z",
        "embargo": "32h",
    }


def _campaign(tmp_path: Path) -> CampaignSpec:
    return CampaignSpec(
        campaign_id="builder-campaign",
        data_snapshot_id="data-v1",
        split_manifest_hash=canonical_payload_sha256(_split()),
        evaluator_contract_hash="evaluator-v1",
        cost_model_hash="cost-v1",
        execution_profile_hash="execution-v1",
        feature_registry_hash="features-v1",
        proposal_root=tmp_path / "discovery" / "proposals",
    )


def _idea() -> MechanismIdea:
    return MechanismIdea(
        proposal_id="mechanism-1",
        title="Cross-coin pressure release",
        family="cross_asset_pressure",
        mechanism_hypothesis="A leader pressure release precedes target residual movement.",
        novelty_type="new_relationship",
        novelty_claim="Target-excluded cross-coin residual relationship.",
        distinct_failure_mode="The residual disappears without persistent leadership.",
        feature_specs=(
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
            },
        ),
        mechanism_graph={
            "nodes": [
                {"id": "pressure", "kind": "feature", "ref": "residual-v1"},
                {"id": "release", "kind": "state_transition", "ref": "reclaim"},
            ],
            "edges": [{"from": "pressure", "to": "release", "relation": "precedes"}],
            "side": "LONG_OR_SHORT",
        },
        expected_forward_behavior={"direction": "continuation"},
        falsification_tests=("matched_null", "shifted_control"),
        kill_criteria={"global": "no cost-adjusted edge"},
        required_data=("BTC_1H_OHLCV", "ETH_1H_OHLCV", "SOL_1H_OHLCV"),
    )


def test_builder_compiles_a_new_idea_into_valid_1h_proposal(tmp_path: Path):
    campaign = _campaign(tmp_path)
    proposal = build_discovery_proposal(_idea(), campaign, split_manifest=_split())

    result = validate_discovery_proposal(proposal)
    assert result.valid is True
    assert proposal["generated_by"] == "autoresearch_discovery_program_v1"
    assert proposal["timeframe"] == "1h"
    assert proposal["live_eligibility"] == "LIVE_INELIGIBLE"


def test_builder_writes_create_only_quarantine_proposal(tmp_path: Path):
    campaign = _campaign(tmp_path)
    proposal = build_discovery_proposal(_idea(), campaign, split_manifest=_split())
    path = write_discovery_proposal(proposal, proposal_root=campaign.proposal_root)

    assert json.loads(path.read_text(encoding="utf-8"))["proposal_id"] == "mechanism-1"
    with pytest.raises(FileExistsError, match="discovery_proposal_is_immutable"):
        write_discovery_proposal(proposal, proposal_root=campaign.proposal_root)


def test_builder_rejects_split_manifest_from_another_campaign(tmp_path: Path):
    campaign = _campaign(tmp_path)
    wrong_split = dict(_split(), holdout_start="2025-09-03T08:00:00Z")
    with pytest.raises(ValueError, match="split_manifest_does_not_match_campaign"):
        build_discovery_proposal(_idea(), campaign, split_manifest=wrong_split)
