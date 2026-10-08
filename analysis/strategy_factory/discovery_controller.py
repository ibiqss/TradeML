# -*- coding: utf-8 -*-
"""Proposal-only controller for the quarantined discovery lane.

This controller intentionally does not call the backtest evaluator, unlock a
holdout, create a blueprint, or write a shadow/live artifact.  It only checks
that a bounded batch of declarative proposals belongs to one frozen campaign
and records immutable quarantine manifests for accepted proposal intake.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from analysis.strategy_factory.discovery_contracts import (
    DEFAULT_QUARANTINE_ROOT,
    DISCOVERY_SCHEMA_VERSION,
    DISCOVERY_SYMBOLS,
    DISCOVERY_TIMEFRAME,
    LIVE_INELIGIBLE,
    build_discovery_manifest,
    proposal_content_hash,
    proposal_signature,
    validate_discovery_proposal,
    validate_quarantine_path,
    write_discovery_manifest,
)
from analysis.strategy_factory.research_contracts import canonical_payload_sha256, file_sha256


CONTROLLER_SCHEMA_VERSION = "discovery_controller_v1"
_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class CampaignSpec:
    """Frozen campaign inputs owned by the human/council, not the agent."""

    campaign_id: str
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    timeframe: str = DISCOVERY_TIMEFRAME
    max_proposals: int = 12
    max_refinements: int = 2
    max_feature_templates: int = 3
    data_snapshot_id: str = ""
    split_manifest_hash: str = ""
    evaluator_contract_hash: str = ""
    cost_model_hash: str = ""
    execution_profile_hash: str = ""
    feature_registry_hash: str = ""
    proposal_root: Path = field(default_factory=lambda: DEFAULT_QUARANTINE_ROOT / "proposals")

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        if not self.campaign_id.strip():
            errors.append("campaign_id_missing")
        elif not _SAFE_ID_PATTERN.fullmatch(self.campaign_id.strip()):
            errors.append("campaign_id_must_be_safe_identifier")
        normalized_symbols = {str(symbol).upper().strip() for symbol in self.symbols}
        if normalized_symbols != set(DISCOVERY_SYMBOLS):
            errors.append("campaign_symbols_must_be_btc_eth_sol")
        if self.timeframe != DISCOVERY_TIMEFRAME:
            errors.append("campaign_timeframe_must_be_1h")
        if not isinstance(self.max_proposals, int) or not 0 < self.max_proposals <= 12:
            errors.append("campaign_max_proposals_out_of_bounds")
        if not isinstance(self.max_refinements, int) or not 0 < self.max_refinements <= 2:
            errors.append("campaign_max_refinements_out_of_bounds")
        if not isinstance(self.max_feature_templates, int) or not 0 < self.max_feature_templates <= 3:
            errors.append("campaign_max_feature_templates_out_of_bounds")
        for field_name in (
            "data_snapshot_id",
            "split_manifest_hash",
            "evaluator_contract_hash",
            "cost_model_hash",
            "execution_profile_hash",
            "feature_registry_hash",
        ):
            if not str(getattr(self, field_name)).strip():
                errors.append(f"campaign_{field_name}_missing")
        return tuple(errors)

    def fingerprint(self) -> str:
        payload = {
            "campaign_id": self.campaign_id,
            "symbols": sorted(str(symbol).upper().strip() for symbol in self.symbols),
            "timeframe": self.timeframe,
            "max_proposals": self.max_proposals,
            "max_refinements": self.max_refinements,
            "max_feature_templates": self.max_feature_templates,
            "data_snapshot_id": self.data_snapshot_id,
            "split_manifest_hash": self.split_manifest_hash,
            "evaluator_contract_hash": self.evaluator_contract_hash,
            "cost_model_hash": self.cost_model_hash,
            "execution_profile_hash": self.execution_profile_hash,
            "feature_registry_hash": self.feature_registry_hash,
        }
        return canonical_payload_sha256(payload)


@dataclass(frozen=True)
class ProposalIntakeResult:
    proposal_id: str
    status: str
    path: str
    errors: tuple[str, ...] = ()
    proposal_hash: str | None = None
    semantic_signature: str | None = None
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "status": self.status,
            "path": self.path,
            "errors": list(self.errors),
            "proposal_hash": self.proposal_hash,
            "semantic_signature": self.semantic_signature,
            "manifest_path": self.manifest_path,
        }


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None, str | None]:
    try:
        raw = path.read_bytes()
        source_hash = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"proposal_read_failed:{type(exc).__name__}", None
    if not isinstance(payload, dict):
        return None, "proposal_json_must_be_object", source_hash
    return payload, None, source_hash


def _lineage_matches_campaign(proposal: Mapping[str, Any], campaign: CampaignSpec) -> list[str]:
    errors: list[str] = []
    lineage = proposal.get("lineage")
    if not isinstance(lineage, Mapping):
        return ["proposal_lineage_missing"]
    expected = {
        "data_snapshot_id": campaign.data_snapshot_id,
        "evaluator_contract_hash": campaign.evaluator_contract_hash,
        "cost_model_hash": campaign.cost_model_hash,
        "execution_profile_hash": campaign.execution_profile_hash,
        "feature_registry_hash": campaign.feature_registry_hash,
    }
    for field_name, expected_value in expected.items():
        if str(lineage.get(field_name, "")) != expected_value:
            errors.append(f"campaign_lineage_mismatch:{field_name}")
    split = proposal.get("split_manifest")
    if not isinstance(split, Mapping) or canonical_payload_sha256(split) != campaign.split_manifest_hash:
        errors.append("campaign_lineage_mismatch:split_manifest_hash")
    if str(proposal.get("campaign_id", "")) != campaign.campaign_id:
        errors.append("proposal_campaign_id_mismatch")
    if proposal.get("timeframe") != campaign.timeframe:
        errors.append("proposal_timeframe_mismatch")
    proposal_symbols = proposal.get("symbols", [])
    if not isinstance(proposal_symbols, (list, tuple, set)):
        errors.append("proposal_symbols_must_be_list")
    elif {str(item).upper() for item in proposal_symbols} != {str(item).upper() for item in campaign.symbols}:
        errors.append("proposal_symbols_mismatch")
    budget = proposal.get("research_budget")
    if isinstance(budget, Mapping):
        for field_name, campaign_limit in (
            ("max_proposals", campaign.max_proposals),
            ("max_refinements", campaign.max_refinements),
            ("max_feature_templates", campaign.max_feature_templates),
        ):
            value = budget.get(field_name)
            if isinstance(value, int) and not isinstance(value, bool) and value > campaign_limit:
                errors.append(f"proposal_budget_exceeds_campaign:{field_name}")
    return errors


def _manifest_path(proposal_id: str, quarantine_root: str | Path) -> Path:
    return Path(quarantine_root).resolve() / "manifests" / f"{proposal_id}.manifest.json"


def _campaign_root(campaign: CampaignSpec) -> Path:
    return campaign.proposal_root.resolve().parent


@contextmanager
def _campaign_lock(campaign: CampaignSpec, *, allow_test_root: bool):
    """Acquire a fail-closed, create-only lock for one campaign intake."""

    root = _campaign_root(campaign)
    default_root = DEFAULT_QUARANTINE_ROOT.resolve()
    if root != default_root and not allow_test_root:
        raise ValueError("quarantine_root_must_be_trusted_default")
    lock_dir = root / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    if lock_dir.is_symlink():
        raise ValueError("campaign_lock_directory_must_not_be_symlink")
    lock_path = lock_dir / f"{campaign.campaign_id}.lock"
    try:
        descriptor = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        try:
            owner_pid = int(lock_path.read_text(encoding="utf-8").split("=", 1)[1].splitlines()[0])
        except (OSError, ValueError, IndexError):
            owner_pid = None
        if owner_pid is not None and owner_pid != os.getpid():
            try:
                os.kill(owner_pid, 0)
            except OSError:
                lock_path.unlink(missing_ok=True)
                descriptor = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            else:
                raise ValueError("campaign_lock_already_held") from exc
        else:
            raise ValueError("campaign_lock_already_held") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()}\ncampaign={campaign.campaign_id}\n".encode("utf-8"))
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


def _load_campaign_accounting(campaign: CampaignSpec) -> tuple[set[str], int]:
    """Read accepted immutable manifests and fail closed on tampering."""

    manifests_root = _campaign_root(campaign) / "manifests"
    if not manifests_root.exists():
        return set(), 0
    signatures: set[str] = set()
    accepted_count = 0
    expected_lineage = {
        "evaluator_contract_hash": campaign.evaluator_contract_hash,
        "data_snapshot_id": campaign.data_snapshot_id,
        "split_manifest_hash": campaign.split_manifest_hash,
        "cost_model_hash": campaign.cost_model_hash,
        "execution_profile_hash": campaign.execution_profile_hash,
        "feature_registry_hash": campaign.feature_registry_hash,
    }
    for path in sorted(manifests_root.glob("*.manifest.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"campaign_accounting_manifest_unreadable:{path.name}") from exc
        if not isinstance(manifest, Mapping) or manifest.get("campaign_id") != campaign.campaign_id:
            continue
        proposal_id = manifest.get("proposal_id")
        if not isinstance(proposal_id, str) or not _SAFE_ID_PATTERN.fullmatch(proposal_id):
            raise ValueError(f"campaign_accounting_proposal_id_invalid:{path.name}")
        supplied_hash = manifest.get("manifest_hash")
        without_hash = dict(manifest)
        without_hash.pop("manifest_hash", None)
        if supplied_hash != canonical_payload_sha256(without_hash):
            raise ValueError(f"campaign_accounting_manifest_tampered:{path.name}")
        lineage = manifest.get("lineage")
        if not isinstance(lineage, Mapping) or any(lineage.get(key) != value for key, value in expected_lineage.items()):
            raise ValueError(f"campaign_accounting_lineage_changed:{path.name}")
        if manifest.get("campaign_fingerprint") != campaign.fingerprint():
            raise ValueError(f"campaign_accounting_campaign_config_changed:{path.name}")
        limits = manifest.get("campaign_limits")
        expected_limits = {
            "max_proposals": campaign.max_proposals,
            "max_refinements": campaign.max_refinements,
            "max_feature_templates": campaign.max_feature_templates,
        }
        if limits != expected_limits:
            raise ValueError(f"campaign_accounting_budget_changed:{path.name}")
        proposal_path = campaign.proposal_root.resolve() / f"{proposal_id}.json"
        if not proposal_path.is_file():
            raise ValueError(f"campaign_accounting_proposal_missing:{path.name}")
        proposal, load_error, proposal_file_hash = _load_json(proposal_path)
        if load_error or proposal is None:
            raise ValueError(f"campaign_accounting_proposal_unreadable:{path.name}")
        source_hashes = manifest.get("source_hashes")
        if not isinstance(source_hashes, Mapping) or source_hashes.get("proposal_file") != proposal_file_hash:
            raise ValueError(f"campaign_accounting_proposal_hash_changed:{path.name}")
        if manifest.get("proposal_hash") != proposal_content_hash(proposal):
            raise ValueError(f"campaign_accounting_proposal_content_changed:{path.name}")
        signature_version = manifest.get("proposal_signature_version")
        if signature_version not in {None, "topology_canonical_v2"}:
            raise ValueError(f"campaign_accounting_signature_version_unknown:{path.name}")
        if manifest.get("proposal_signature") != proposal_signature(proposal, legacy=signature_version is None):
            raise ValueError(f"campaign_accounting_proposal_signature_changed:{path.name}")
        # Verify old immutable bytes in their original domain, then use the
        # current topology domain for novelty. Historical duplicate intake
        # still consumes its original budget; it is never resealed or reset.
        signature = proposal_signature(proposal)
        if not isinstance(signature, str) or not signature:
            raise ValueError(f"campaign_accounting_signature_missing:{path.name}")
        if signature in signatures and signature_version is not None:
            raise ValueError(f"campaign_accounting_duplicate_signature:{path.name}")
        signatures.add(signature)
        accepted_count += 1
    return signatures, accepted_count


def intake_proposal(
    path: str | Path,
    campaign: CampaignSpec,
    *,
    existing_signatures: Iterable[str] = (),
    allow_test_root: bool = False,
    _campaign_lock_held: bool = False,
) -> ProposalIntakeResult:
    """Validate one proposal and, if valid, record only a quarantine manifest."""

    campaign_errors = campaign.validate()
    if campaign_errors:
        raise ValueError(";".join(campaign_errors))
    if not _campaign_lock_held:
        with _campaign_lock(campaign, allow_test_root=allow_test_root):
            persisted_signatures, _ = _load_campaign_accounting(campaign)
            return intake_proposal(
                path,
                campaign,
                existing_signatures=set(existing_signatures) | persisted_signatures,
                allow_test_root=allow_test_root,
                _campaign_lock_held=True,
            )

    proposal_path = Path(path)
    try:
        proposal_path = validate_quarantine_path(proposal_path, campaign.proposal_root)
    except ValueError as exc:
        return ProposalIntakeResult("", "REJECTED", str(proposal_path), (str(exc),))
    if not proposal_path.is_file():
        return ProposalIntakeResult("", "REJECTED", str(proposal_path), ("proposal_file_missing",))
    proposal, load_error, proposal_file_hash = _load_json(proposal_path)
    if load_error or proposal is None:
        return ProposalIntakeResult("", "REJECTED", str(proposal_path), (load_error or "proposal_invalid",))
    proposal_id = str(proposal.get("proposal_id", ""))
    try:
        semantic_signature = proposal_signature(proposal)
    except ValueError as exc:
        # Unsupported canonicalization is a typed, non-consuming rejection,
        # not a crash that aborts all remaining proposal intake.
        return ProposalIntakeResult(proposal_id, "REJECTED", str(proposal_path), (str(exc),))
    validation = validate_discovery_proposal(proposal, existing_signatures=existing_signatures)
    errors = list(validation.errors)
    errors.extend(_lineage_matches_campaign(proposal, campaign))
    if errors:
        return ProposalIntakeResult(
            proposal_id,
            "REJECTED",
            str(proposal_path),
            tuple(dict.fromkeys(errors)),
            proposal_hash=validation.proposal_hash,
            semantic_signature=semantic_signature,
        )
    if proposal_file_hash is None or file_sha256(proposal_path) != proposal_file_hash:
        return ProposalIntakeResult(
            proposal_id,
            "REJECTED",
            str(proposal_path),
            ("proposal_changed_during_intake",),
            proposal_hash=validation.proposal_hash,
            semantic_signature=semantic_signature,
        )

    lineage = proposal["lineage"]
    manifest = build_discovery_manifest(
        proposal,
        source_hashes={
            "proposal_file": str(proposal_file_hash),
            "controller_file": file_sha256(Path(__file__)),
        },
        evaluator_contract_hash=str(lineage["evaluator_contract_hash"]),
        data_snapshot_id=str(lineage["data_snapshot_id"]),
        split_manifest_hash=campaign.split_manifest_hash,
        cost_model_hash=str(lineage["cost_model_hash"]),
        execution_profile_hash=str(lineage["execution_profile_hash"]),
        feature_registry_hash=str(lineage["feature_registry_hash"]),
        campaign_limits={
            "max_proposals": campaign.max_proposals,
            "max_refinements": campaign.max_refinements,
            "max_feature_templates": campaign.max_feature_templates,
        },
        campaign_fingerprint=campaign.fingerprint(),
    )
    quarantine_root = campaign.proposal_root.parent
    manifest_path = _manifest_path(proposal_id, quarantine_root)
    try:
        written = write_discovery_manifest(
            manifest_path,
            manifest,
            quarantine_root=quarantine_root,
            allow_test_root=allow_test_root,
        )
    except (OSError, ValueError, FileExistsError) as exc:
        return ProposalIntakeResult(
            proposal_id,
            "REJECTED",
            str(proposal_path),
            (f"manifest_write_failed:{type(exc).__name__}:{exc}",),
            proposal_hash=validation.proposal_hash,
            semantic_signature=semantic_signature,
        )
    return ProposalIntakeResult(
        proposal_id,
        "ACCEPTED_PROPOSAL_ONLY",
        str(proposal_path),
        proposal_hash=validation.proposal_hash,
        semantic_signature=semantic_signature,
        manifest_path=str(written),
    )


def run_proposal_only_campaign(
    proposal_paths: Sequence[str | Path],
    campaign: CampaignSpec,
    *,
    allow_test_root: bool = False,
) -> dict[str, Any]:
    """Run bounded proposal intake; never invokes an evaluator or promotion path."""

    campaign_errors = campaign.validate()
    if campaign_errors:
        raise ValueError(";".join(campaign_errors))
    if len(proposal_paths) > campaign.max_proposals:
        raise ValueError("campaign_proposal_budget_exceeded")

    results: list[ProposalIntakeResult] = []
    persisted_count = 0
    with _campaign_lock(campaign, allow_test_root=allow_test_root):
        persisted_signatures, persisted_count = _load_campaign_accounting(campaign)
        if persisted_count + len(proposal_paths) > campaign.max_proposals:
            raise ValueError("campaign_proposal_budget_exceeded")
        signatures: set[str] = set(persisted_signatures)
        for path in proposal_paths:
            result = intake_proposal(
                path,
                campaign,
                existing_signatures=signatures,
                allow_test_root=allow_test_root,
                _campaign_lock_held=True,
            )
            results.append(result)
            if result.status == "ACCEPTED_PROPOSAL_ONLY" and result.semantic_signature:
                signatures.add(result.semantic_signature)

    return {
        "schema_version": CONTROLLER_SCHEMA_VERSION,
        "discovery_contract_version": DISCOVERY_SCHEMA_VERSION,
        "campaign_id": campaign.campaign_id,
        "symbols": list(campaign.symbols),
        "timeframe": campaign.timeframe,
        "mode": "PROPOSAL_ONLY_NO_EVALUATOR",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "live_eligibility": LIVE_INELIGIBLE,
        "holdout_access": "SEALED_FROM_DISCOVERY",
        "accepted_count": sum(result.status == "ACCEPTED_PROPOSAL_ONLY" for result in results),
        "rejected_count": sum(result.status == "REJECTED" for result in results),
        "budget": {
            "max_proposals": campaign.max_proposals,
            "submitted": len(results),
            "accepted_total": persisted_count + sum(result.status == "ACCEPTED_PROPOSAL_ONLY" for result in results),
            "remaining": campaign.max_proposals - persisted_count - sum(
                result.status == "ACCEPTED_PROPOSAL_ONLY" for result in results
            ),
        },
        "results": [result.to_dict() for result in results],
    }
