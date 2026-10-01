# -*- coding: utf-8 -*-
"""Build declarative discovery proposals for the autoresearch-style lane.

This module is intentionally a proposal compiler, not an evaluator.  It lets
the agent introduce a genuinely new feature/mechanism graph while keeping the
campaign lineage, 1h scope, holdout policy and live-ineligible flags fixed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis.strategy_factory.discovery_contracts import (
    DISCOVERY_SCHEMA_VERSION,
    DISCOVERY_TIMEFRAME,
    LIVE_INELIGIBLE,
    validate_quarantine_path,
)
from analysis.strategy_factory.discovery_controller import CampaignSpec


@dataclass(frozen=True)
class MechanismIdea:
    """A mechanism hypothesis supplied by the agent/council, not by optimizer output."""

    proposal_id: str
    title: str
    family: str
    mechanism_hypothesis: str
    novelty_type: str
    novelty_claim: str
    distinct_failure_mode: str
    feature_specs: tuple[Mapping[str, Any], ...]
    mechanism_graph: Mapping[str, Any]
    expected_forward_behavior: Mapping[str, Any]
    falsification_tests: tuple[str, ...]
    kill_criteria: Mapping[str, Any]
    required_data: tuple[str, ...]
    novelty_source: str | None = None
    research_budget: Mapping[str, int] | None = None


def _split_hash(split_manifest: Mapping[str, Any]) -> str:
    from analysis.strategy_factory.research_contracts import canonical_payload_sha256

    return canonical_payload_sha256(split_manifest)


def build_discovery_proposal(
    idea: MechanismIdea,
    campaign: CampaignSpec,
    *,
    split_manifest: Mapping[str, Any],
    state: str = "DISCOVERY_PROPOSAL",
) -> dict[str, Any]:
    """Compile one mechanism idea into the versioned 1h discovery contract."""

    campaign_errors = campaign.validate()
    if campaign_errors:
        raise ValueError(";".join(campaign_errors))
    if _split_hash(split_manifest) != campaign.split_manifest_hash:
        raise ValueError("split_manifest_does_not_match_campaign")
    budget = dict(idea.research_budget or {})
    budget.setdefault("max_proposals", campaign.max_proposals)
    budget.setdefault("max_refinements", campaign.max_refinements)
    budget.setdefault("max_feature_templates", campaign.max_feature_templates)
    lineage = {
        "data_snapshot_id": campaign.data_snapshot_id,
        "feature_registry_hash": campaign.feature_registry_hash,
        "evaluator_contract_hash": campaign.evaluator_contract_hash,
        "cost_model_hash": campaign.cost_model_hash,
        "execution_profile_hash": campaign.execution_profile_hash,
    }
    return {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "proposal_id": idea.proposal_id,
        "campaign_id": campaign.campaign_id,
        "state": state,
        "title": idea.title,
        "family": idea.family,
        "symbols": list(campaign.symbols),
        "timeframe": DISCOVERY_TIMEFRAME,
        "mechanism_hypothesis": idea.mechanism_hypothesis,
        "novelty_type": idea.novelty_type,
        "novelty_claim": idea.novelty_claim,
        "novelty_source": idea.novelty_source,
        "distinct_failure_mode": idea.distinct_failure_mode,
        "feature_specs": [dict(spec) for spec in idea.feature_specs],
        "mechanism_graph": dict(idea.mechanism_graph),
        "expected_forward_behavior": dict(idea.expected_forward_behavior),
        "falsification_tests": list(idea.falsification_tests),
        "kill_criteria": dict(idea.kill_criteria),
        "required_data": list(idea.required_data),
        "research_budget": budget,
        "lineage": lineage,
        "split_manifest": dict(split_manifest),
        "holdout_policy": {
            "discovery_access": False,
            "metrics_access": False,
            "one_shot": True,
            "retune_after_release": False,
        },
        "research_only": True,
        "live_eligibility": LIVE_INELIGIBLE,
        "generated_by": "autoresearch_discovery_program_v1",
    }


def write_discovery_proposal(
    proposal: Mapping[str, Any],
    *,
    proposal_root: str | Path,
) -> Path:
    """Create one proposal file without allowing overwrite or path escape."""

    proposal_id = proposal.get("proposal_id")
    if not isinstance(proposal_id, str) or not proposal_id.strip():
        raise ValueError("proposal_id_missing")
    target = validate_quarantine_path(Path(proposal_root) / f"{proposal_id}.json", proposal_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink():
        raise ValueError("proposal_parent_must_not_be_symlink")
    payload = (json.dumps(dict(proposal), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        descriptor = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise FileExistsError("discovery_proposal_is_immutable") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor != -1:
            os.close(descriptor)
    return target
