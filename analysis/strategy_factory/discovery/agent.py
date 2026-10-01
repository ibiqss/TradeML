# -*- coding: utf-8 -*-
"""LLM proposal adapter for the quarantine-only discovery lane.

The model can suggest one declarative mechanism.  The existing discovery
builder/controller remain the only writers and validators for proposal intake.
There is intentionally no evaluator, holdout, shadow, or exchange tool here.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from analysis.strategy_factory.discovery.memory import MemoryCandidate, ResearchMemoryStore, utc_now
from analysis.strategy_factory.discovery.proposal_builder import (
    MechanismIdea,
    build_discovery_proposal,
    write_discovery_proposal,
)
from analysis.strategy_factory.discovery_controller import CampaignSpec, ProposalIntakeResult, intake_proposal


class CompletionClient(Protocol):
    def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str: ...


@dataclass(frozen=True)
class OpenAICompatibleClient:
    """Minimal OpenAI-compatible client for Ollama or another local gateway."""

    model: str
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str | None = None
    timeout_seconds: float = 90.0

    def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str:
        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": float(temperature),
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        token = self.api_key or os.getenv("OPENAI_API_KEY")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"LLM provider request failed: {exc}") from exc
        try:
            result = json.loads(raw)
            return str(result["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("LLM provider returned an invalid chat completion") from exc


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _parse_json_object(raw: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    text = str(raw).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("agent response is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("agent response must be a JSON object")
    return value


def _idea_from_payload(payload: Mapping[str, Any]) -> MechanismIdea:
    required = (
        "proposal_id",
        "title",
        "family",
        "mechanism_hypothesis",
        "novelty_type",
        "novelty_claim",
        "distinct_failure_mode",
        "feature_specs",
        "mechanism_graph",
        "expected_forward_behavior",
        "falsification_tests",
        "kill_criteria",
        "required_data",
    )
    missing = [field for field in required if not payload.get(field)]
    if missing:
        raise ValueError("agent proposal fields missing: " + ",".join(missing))
    proposal_id = str(payload["proposal_id"]).strip()
    if not _SAFE_ID.fullmatch(proposal_id):
        raise ValueError("agent proposal_id is not a safe identifier")
    feature_specs = payload["feature_specs"]
    if not isinstance(feature_specs, list) or not all(isinstance(item, Mapping) for item in feature_specs):
        raise ValueError("agent feature_specs must be a list of objects")
    falsification_tests = payload["falsification_tests"]
    required_data = payload["required_data"]
    if not isinstance(falsification_tests, list) or not all(isinstance(item, str) for item in falsification_tests):
        raise ValueError("agent falsification_tests must be a string list")
    if not isinstance(required_data, list) or not all(isinstance(item, str) for item in required_data):
        raise ValueError("agent required_data must be a string list")
    return MechanismIdea(
        proposal_id=proposal_id,
        title=str(payload["title"]),
        family=str(payload["family"]),
        mechanism_hypothesis=str(payload["mechanism_hypothesis"]),
        novelty_type=str(payload["novelty_type"]),
        novelty_claim=str(payload["novelty_claim"]),
        distinct_failure_mode=str(payload["distinct_failure_mode"]),
        feature_specs=tuple(dict(item) for item in feature_specs),
        mechanism_graph=dict(payload["mechanism_graph"]),
        expected_forward_behavior=dict(payload["expected_forward_behavior"]),
        falsification_tests=tuple(falsification_tests),
        kill_criteria=dict(payload["kill_criteria"]),
        required_data=tuple(required_data),
        novelty_source=str(payload["novelty_source"]) if payload.get("novelty_source") else None,
        research_budget=dict(payload["research_budget"]) if isinstance(payload.get("research_budget"), Mapping) else None,
    )


class DiscoveryAgent:
    """Generate one bounded proposal and pass it through existing intake."""

    def __init__(self, client: CompletionClient, memory: ResearchMemoryStore) -> None:
        self.client = client
        self.memory = memory

    def build_prompt(self, *, objective: str, campaign: CampaignSpec) -> tuple[str, str]:
        memories = self.memory.recall(objective, limit=12)
        recent_reviews = self.memory.recent_reviews(limit=5)
        system = (
            "You are a mechanism-first crypto research discovery agent. "
            "Return exactly one JSON object matching the requested schema. "
            "You may propose only a declarative 1h BTC/ETH/SOL mechanism. "
            "Never propose orders, leverage, live configuration, evaluator edits, "
            "holdout access, or lower-timeframe signal logic."
        )
        user = json.dumps(
            {
                "objective": objective,
                "campaign": {
                    "campaign_id": campaign.campaign_id,
                    "symbols": list(campaign.symbols),
                    "timeframe": campaign.timeframe,
                    "max_proposals": campaign.max_proposals,
                    "max_refinements": campaign.max_refinements,
                    "max_feature_templates": campaign.max_feature_templates,
                    "data_snapshot_id": campaign.data_snapshot_id,
                    "split_manifest_hash": campaign.split_manifest_hash,
                    "evaluator_contract_hash": campaign.evaluator_contract_hash,
                    "cost_model_hash": campaign.cost_model_hash,
                    "execution_profile_hash": campaign.execution_profile_hash,
                    "feature_registry_hash": campaign.feature_registry_hash,
                },
                "negative_and_prior_memory": memories,
                "recent_direction_reviews": recent_reviews,
                "required_output_fields": [
                    "proposal_id", "title", "family", "mechanism_hypothesis", "novelty_type",
                    "novelty_claim", "novelty_source", "distinct_failure_mode", "feature_specs",
                    "mechanism_graph", "expected_forward_behavior", "falsification_tests",
                    "kill_criteria", "required_data", "research_budget",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        return system, user

    def propose(self, *, objective: str, campaign: CampaignSpec) -> MechanismIdea:
        system, user = self.build_prompt(objective=objective, campaign=campaign)
        return _idea_from_payload(_parse_json_object(self.client.complete(system=system, user=user)))

    def propose_and_intake(
        self,
        *,
        objective: str,
        campaign: CampaignSpec,
        split_manifest: Mapping[str, Any],
        allow_test_root: bool = False,
    ) -> dict[str, Any]:
        idea = self.propose(objective=objective, campaign=campaign)
        proposal = build_discovery_proposal(idea, campaign, split_manifest=split_manifest)
        proposal_path = write_discovery_proposal(proposal, proposal_root=campaign.proposal_root)
        result: ProposalIntakeResult = intake_proposal(
            proposal_path,
            campaign,
            allow_test_root=allow_test_root,
        )
        proposal_hash = hashlib.sha256(proposal_path.read_bytes()).hexdigest()
        accepted = result.status == "ACCEPTED_PROPOSAL_ONLY"
        memory_statement = (
            f"Proposal {idea.proposal_id} entered quarantine-only intake; this is not evidence of edge or promotion."
            if accepted
            else f"Proposal {idea.proposal_id} was rejected by discovery intake: {', '.join(result.errors) or 'unknown rejection'}."
        )
        memory_id = self.memory.record_memory(
            MemoryCandidate(
                kind="hypothesis" if accepted else "negative_evidence",
                subject=f"proposal:{idea.proposal_id}",
                statement=memory_statement,
                evidence_refs=(f"proposal:{idea.proposal_id}", f"intake:{result.status}"),
                source_hashes=(proposal_hash,),
                as_of=utc_now(),
                confidence=0.55 if accepted else 0.9,
                metadata={"proposal_path": str(proposal_path), "intake_errors": list(result.errors)},
            )
        )
        return {
            "schema_version": "discovery_agent_run_v1",
            "generated_at_utc": utc_now(),
            "objective": objective,
            "research_only": True,
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "proposal": proposal,
            "proposal_path": str(proposal_path),
            "intake": result.to_dict(),
            "memory_id": memory_id,
        }


def _load_campaign(path: str | Path) -> CampaignSpec:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("campaign JSON must be an object")
    values = dict(payload)
    values["proposal_root"] = Path(values.get("proposal_root", "analysis/strategy_factory/discovery/proposals"))
    allowed = {
        "campaign_id",
        "symbols",
        "timeframe",
        "max_proposals",
        "max_refinements",
        "max_feature_templates",
        "data_snapshot_id",
        "split_manifest_hash",
        "evaluator_contract_hash",
        "cost_model_hash",
        "execution_profile_hash",
        "feature_registry_hash",
        "proposal_root",
    }
    return CampaignSpec(**{key: values[key] for key in allowed if key in values})


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one quarantine-only discovery proposal with an LLM")
    parser.add_argument("--campaign-json", required=True)
    parser.add_argument("--split-manifest-json", required=True)
    parser.add_argument("--objective", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--memory-db", default="analysis/agent_memory.sqlite3")
    parser.add_argument("--allow-test-root", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    campaign = _load_campaign(args.campaign_json)
    split_manifest = json.loads(Path(args.split_manifest_json).read_text(encoding="utf-8"))
    result = DiscoveryAgent(
        OpenAICompatibleClient(model=args.model, base_url=args.base_url),
        ResearchMemoryStore(args.memory_db),
    )
    try:
        output = result.propose_and_intake(
            objective=args.objective,
            campaign=campaign,
            split_manifest=split_manifest,
            allow_test_root=args.allow_test_root,
        )
    finally:
        result.memory.close()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
