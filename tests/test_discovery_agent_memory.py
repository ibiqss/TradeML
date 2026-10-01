# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from analysis.strategy_factory.discovery.memory import MemoryCandidate, ResearchMemoryStore, validate_memory_candidate
from analysis.strategy_factory.discovery.agent import DiscoveryAgent
from analysis.strategy_factory.discovery_controller import CampaignSpec
from analysis.strategy_factory.research_contracts import canonical_payload_sha256
from analysis.strategy_factory.discovery.self_improvement import derive_cycle_review, persist_cycle_review


def _as_of(days_ago: int = 0) -> str:
    value = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def test_memory_requires_evidence_and_rejects_future_or_operational_claims() -> None:
    missing = MemoryCandidate(
        kind="lesson",
        subject="candidate:x",
        statement="A lesson without a source.",
        evidence_refs=(),
        as_of=_as_of(),
        confidence=0.8,
    )
    assert "memory_evidence_refs_required" in validate_memory_candidate(missing)

    future = MemoryCandidate(
        kind="outcome",
        subject="candidate:x",
        statement="Observed outcome.",
        evidence_refs=("report:abc",),
        as_of=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        confidence=0.8,
    )
    assert "memory_as_of_in_future" in validate_memory_candidate(future)

    operational = MemoryCandidate(
        kind="lesson",
        subject="candidate:x",
        statement="The agent should place_order after this result.",
        evidence_refs=("report:abc",),
        as_of=_as_of(),
        confidence=0.8,
    )
    assert "memory_contains_operational_secret_or_execution_token" in validate_memory_candidate(operational)


def test_memory_store_is_idempotent_and_keyword_recall_is_deterministic(tmp_path) -> None:
    candidate = MemoryCandidate(
        kind="negative_evidence",
        subject="candidate:premium_reject",
        statement="Funding premium rejection failed the holdout gate.",
        evidence_refs=("report:abc",),
        as_of=_as_of(2),
        confidence=0.9,
    )
    with ResearchMemoryStore(tmp_path / "memory.sqlite3") as store:
        first = store.record_memory(candidate)
        second = store.record_memory(candidate)
        assert first == second
        rows = store.recall("funding holdout", subject="premium")
        assert len(rows) == 1
        assert rows[0]["memory_id"] == first


def test_self_improvement_persists_negative_evidence_and_direction(tmp_path) -> None:
    report = {
        "report": "EDGE_INCUBATION_CYCLE",
        "generated_at_utc": _as_of(),
        "cycle_status": {
            "state": "KILL_INCUBATION",
            "action": "ARCHIVE_OR_REWORK_MECHANISM",
            "reason": "Holdout and stress failed.",
        },
        "validation_runs": [
            {
                "symbol": "SOL",
                "status": "GENERATED",
                "decision": "KILL",
                "failed_gates": ["holdout_positive", "stress_positive"],
            }
        ],
    }
    review = derive_cycle_review(report, cycle_id="cycle_001", evidence_refs=("manifest:abc",))
    assert review.decision == "KILL"
    assert any(item.kind == "negative_evidence" for item in review.memory_candidates)

    with ResearchMemoryStore(tmp_path / "memory.sqlite3") as store:
        saved = persist_cycle_review(review, store)
        assert saved["review_id"].startswith("review_")
        assert len(saved["memory_ids"]) == 2
        assert store.recent_reviews()[0]["decision"] == "KILL"


def test_self_improvement_rejects_future_report_timestamp() -> None:
    report = {
        "report": "EDGE_INCUBATION_CYCLE",
        "generated_at_utc": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
        "cycle_status": {"state": "RESEARCH_MORE", "reason": "Need more data."},
    }
    review = derive_cycle_review(report, cycle_id="future_cycle")
    with pytest.raises(ValueError, match="memory_as_of_in_future"):
        with ResearchMemoryStore(":memory:") as store:
            persist_cycle_review(review, store)


class _FakeCompletionClient:
    def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str:
        return {
            "proposal_id": "llm-mechanism-1",
            "title": "Cross asset pressure release",
            "family": "cross_asset_pressure",
            "mechanism_hypothesis": "Leader pressure release precedes target residual movement.",
            "novelty_type": "new_relationship",
            "novelty_claim": "Target-excluded residual relationship.",
            "novelty_source": "synchronized cross-asset candles",
            "distinct_failure_mode": "The residual disappears without persistent leadership.",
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
            "kill_criteria": {"global": "no cost-adjusted edge"},
            "required_data": ["BTC_1H_OHLCV", "ETH_1H_OHLCV", "SOL_1H_OHLCV"],
        }


def test_agent_uses_existing_builder_and_controller_for_quarantine_only_intake(tmp_path) -> None:
    split = {
        "development_end": "2025-05-01T00:00:00Z",
        "selection_end": "2025-09-01T00:00:00Z",
        "holdout_start": "2025-09-02T08:00:00Z",
        "holdout_end": "2026-08-22T00:00:00Z",
        "embargo": "32h",
    }
    campaign = CampaignSpec(
        campaign_id="agent-campaign",
        data_snapshot_id="data-v1",
        split_manifest_hash=canonical_payload_sha256(split),
        evaluator_contract_hash="evaluator-v1",
        cost_model_hash="cost-v1",
        execution_profile_hash="execution-v1",
        feature_registry_hash="features-v1",
        proposal_root=tmp_path / "discovery" / "proposals",
    )
    with ResearchMemoryStore(tmp_path / "memory.sqlite3") as store:
        result = DiscoveryAgent(_FakeCompletionClient(), store).propose_and_intake(
            objective="Find one materially distinct 1h mechanism",
            campaign=campaign,
            split_manifest=split,
            allow_test_root=True,
        )
        assert result["intake"]["status"] == "ACCEPTED_PROPOSAL_ONLY"
        assert result["proposal"]["research_only"] is True
        assert result["proposal"]["live_eligibility"] == "LIVE_INELIGIBLE"
        assert result["memory_id"].startswith("mem_")
        assert not (tmp_path / "blueprints").exists()
