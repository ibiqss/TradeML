# -*- coding: utf-8 -*-
"""Quarantined discovery contracts for mechanism-first research.

This module is deliberately a boundary, not a second backtest engine.  A
discovery agent may create declarative feature/mechanism proposals and draft
artifacts in quarantine.  The canonical evaluator, validation gates,
holdout, active registries and live configuration remain outside this
contract.
"""

from __future__ import annotations

import json
import itertools
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from analysis.strategy_factory.mechanism import normalize_required_data
from analysis.strategy_factory.research_contracts import canonical_payload_sha256, file_sha256


DISCOVERY_SCHEMA_VERSION = "discovery_contract_v1"
PROPOSAL_SIGNATURE_VERSION = "topology_canonical_v2"
DISCOVERY_TIMEFRAME = "1h"
DISCOVERY_SYMBOLS = frozenset({"BTCUSDT", "ETHUSDT", "SOLUSDT"})
LIVE_INELIGIBLE = "LIVE_INELIGIBLE"
DEFAULT_QUARANTINE_ROOT = Path(__file__).resolve().parent / "discovery"

APPROVED_DISCOVERY_DATA = frozenset(
    {
        "BTC_1H_OHLCV",
        "ETH_1H_OHLCV",
        "SOL_1H_OHLCV",
        "FEATURE_LAYER",
        "FUTURES_CONTEXT",
        "FUNDING",
        "PREMIUM_INDEX",
        "MICROSTRUCTURE",
        "SPOT_MICROSTRUCTURE",
        "LIQUIDATIONS",
        "ORDER_BOOK",
    }
)

ALLOWED_MISSINGNESS_POLICIES = frozenset({"fail_closed", "drop_event", "explicit_missing_flag"})
MAX_PILOT_PROPOSALS = 12
MAX_PILOT_REFINEMENTS = 2
MAX_PILOT_FEATURE_TEMPLATES = 3
_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")

_CONTEXT_INPUTS_REQUIRING_PROVENANCE = frozenset(
    {
        "FEATURE_LAYER",
        "FUTURES_CONTEXT",
        "FUNDING",
        "PREMIUM_INDEX",
        "MICROSTRUCTURE",
        "SPOT_MICROSTRUCTURE",
        "LIQUIDATIONS",
        "ORDER_BOOK",
    }
)

_DISCOVERY_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "proposal_id",
        "campaign_id",
        "proposal_hash",
        "proposal_signature",
        "proposal_signature_version",
        "source_hashes",
        "lineage",
        "research_only",
        "live_promotion",
        "strategy_candidate_generation",
        "live_eligibility",
        "holdout_access",
        "promotion_writes",
        "campaign_limits",
        "campaign_fingerprint",
        "manifest_hash",
    }
)


class DiscoveryState(str, Enum):
    IDEA = "IDEA"
    DISCOVERY_PROPOSAL = "DISCOVERY_PROPOSAL"
    MECHANISM_REVIEWED = "MECHANISM_REVIEWED"
    DEV_SURVIVOR = "DEV_SURVIVOR"
    BLUEPRINT_DRAFT = "BLUEPRINT_DRAFT"
    CANONICAL_VALIDATED = "CANONICAL_VALIDATED"
    HOLDOUT_UNLOCKED = "HOLDOUT_UNLOCKED"
    SHADOW_ELIGIBLE = "SHADOW_ELIGIBLE"
    SHADOW_OBSERVATION = "SHADOW_OBSERVATION"
    RESEARCH_MORE = "RESEARCH_MORE"
    KILLED = "KILLED"


DISCOVERY_TERMINAL_STATES = frozenset({DiscoveryState.KILLED.value})

_STATE_TRANSITIONS: dict[str, frozenset[str]] = {
    DiscoveryState.IDEA.value: frozenset({DiscoveryState.DISCOVERY_PROPOSAL.value}),
    DiscoveryState.DISCOVERY_PROPOSAL.value: frozenset(
        {DiscoveryState.MECHANISM_REVIEWED.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.MECHANISM_REVIEWED.value: frozenset(
        {DiscoveryState.DEV_SURVIVOR.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.DEV_SURVIVOR.value: frozenset(
        {DiscoveryState.BLUEPRINT_DRAFT.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.BLUEPRINT_DRAFT.value: frozenset(
        {DiscoveryState.CANONICAL_VALIDATED.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.CANONICAL_VALIDATED.value: frozenset(
        {DiscoveryState.HOLDOUT_UNLOCKED.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.HOLDOUT_UNLOCKED.value: frozenset(
        {DiscoveryState.SHADOW_ELIGIBLE.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.SHADOW_ELIGIBLE.value: frozenset(
        {DiscoveryState.SHADOW_OBSERVATION.value, DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.SHADOW_OBSERVATION.value: frozenset(
        {DiscoveryState.RESEARCH_MORE.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.RESEARCH_MORE.value: frozenset(
        {DiscoveryState.DISCOVERY_PROPOSAL.value, DiscoveryState.KILLED.value}
    ),
    DiscoveryState.KILLED.value: frozenset(),
}


REQUIRED_DISCOVERY_FIELDS = (
    "schema_version",
    "proposal_id",
    "campaign_id",
    "state",
    "title",
    "family",
    "symbols",
    "timeframe",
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
    "research_budget",
    "lineage",
    "split_manifest",
    "holdout_policy",
    "research_only",
    "live_eligibility",
)

ALLOWED_NOVELTY_TYPES = frozenset(
    {
        "new_observable",
        "new_state_transition",
        "new_relationship",
        "new_mechanism_graph",
        "new_data_contract",
    }
)

ALLOWED_FEATURE_OPERATORS = frozenset(
    {
        "lag",
        "difference",
        "ratio",
        "rolling_mean",
        "rolling_std",
        "rolling_rank",
        "rolling_quantile",
        "rolling_zscore",
        "cross_sectional_rank",
        "cross_asset_residual",
        "interaction",
        "state_transition",
        "boolean_and",
        "boolean_or",
        "asof_join",
    }
)

FORBIDDEN_FEATURE_TOKENS = frozenset(
    {
        "future",
        "futur",
        "lookahead",
        "look_ahead",
        "centered",
        "backfill",
        "target_return",
        "5m",
        "15m",
        "5min",
        "15min",
        "5 minute",
        "15 minute",
    }
)

_TRANSITION_EVIDENCE: dict[str, tuple[str, ...]] = {
    DiscoveryState.MECHANISM_REVIEWED.value: ("contract_valid", "novelty_passed"),
    DiscoveryState.DEV_SURVIVOR.value: ("event_diagnostics_passed", "control_checks_passed"),
    DiscoveryState.BLUEPRINT_DRAFT.value: ("blueprint_complete",),
    DiscoveryState.CANONICAL_VALIDATED.value: ("canonical_validation_passed",),
    DiscoveryState.HOLDOUT_UNLOCKED.value: ("holdout_release_approved",),
    DiscoveryState.SHADOW_ELIGIBLE.value: ("holdout_result_final", "execution_parity_passed"),
    DiscoveryState.SHADOW_OBSERVATION.value: ("manual_shadow_approval",),
}

_TRUSTED_EVIDENCE_STATES = frozenset(
    {
        DiscoveryState.CANONICAL_VALIDATED.value,
        DiscoveryState.HOLDOUT_UNLOCKED.value,
        DiscoveryState.SHADOW_ELIGIBLE.value,
        DiscoveryState.SHADOW_OBSERVATION.value,
    }
)

_EXPECTED_AUTHORITIES: dict[str, frozenset[str]] = {
    DiscoveryState.MECHANISM_REVIEWED.value: frozenset({"discovery_validator"}),
    DiscoveryState.DEV_SURVIVOR.value: frozenset({"discovery_evaluator"}),
    DiscoveryState.CANONICAL_VALIDATED.value: frozenset({"canonical_evaluator"}),
    DiscoveryState.HOLDOUT_UNLOCKED.value: frozenset({"holdout_authority"}),
    DiscoveryState.SHADOW_ELIGIBLE.value: frozenset({"canonical_evaluator", "shadow_parity_authority"}),
    DiscoveryState.SHADOW_OBSERVATION.value: frozenset({"manual_council"}),
}


@dataclass(frozen=True)
class DiscoveryValidation:
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    proposal_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "proposal_hash": self.proposal_hash,
        }


def _has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _string(value: Any) -> str:
    if isinstance(value, Enum):
        return str(value.value).strip()
    return str(value).strip()


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_safe_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_SAFE_ID_PATTERN.fullmatch(value.strip()))


def _contains_forbidden_token(value: Any) -> bool:
    if isinstance(value, str):
        lowered = value.lower()
        return any(token in lowered for token in FORBIDDEN_FEATURE_TOKENS)
    if isinstance(value, Mapping):
        return any(_contains_forbidden_token(k) or _contains_forbidden_token(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_forbidden_token(item) for item in value)
    return False


def _normalized_symbols(values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set)):
        return ()
    return tuple(sorted({_string(value).upper() for value in values if _string(value)}))


def _validate_feature_specs(specs: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(specs, list) or not specs:
        return ["feature_specs_missing_or_invalid"]
    for index, feature in enumerate(specs):
        prefix = f"feature_specs[{index}]"
        if not isinstance(feature, dict):
            errors.append(f"{prefix}_must_be_object")
            continue
        for field in ("feature_id", "inputs", "operators", "lookback_bars", "availability", "missingness", "fit_scope", "expected_role"):
            if not _has_content(feature.get(field)):
                errors.append(f"{prefix}.{field}_missing")
        inputs = feature.get("inputs", [])
        if not isinstance(inputs, list) or not inputs or any(not isinstance(item, str) for item in inputs):
            errors.append(f"{prefix}.inputs_must_be_string_list")
        else:
            normalized_inputs = {normalize_required_data(item) for item in inputs}
            unknown_inputs = sorted(normalized_inputs - APPROVED_DISCOVERY_DATA)
            errors.extend(f"{prefix}.unapproved_input:{item}" for item in unknown_inputs)
            context_inputs = normalized_inputs & _CONTEXT_INPUTS_REQUIRING_PROVENANCE
            if context_inputs:
                if feature.get("input_timeframe") != DISCOVERY_TIMEFRAME:
                    errors.append(f"{prefix}.context_input_timeframe_must_be_1h")
                if feature.get("point_in_time") is not True:
                    errors.append(f"{prefix}.context_point_in_time_must_be_true")
        operators = feature.get("operators", [])
        operator_list = operators if isinstance(operators, list) else []
        if isinstance(operators, list):
            unknown = sorted(set(map(_string, operators)) - ALLOWED_FEATURE_OPERATORS)
            errors.extend(f"{prefix}.unknown_operator:{item}" for item in unknown)
        else:
            errors.append(f"{prefix}.operators_must_be_list")
        lookbacks = feature.get("lookback_bars", [])
        if not isinstance(lookbacks, list) or not lookbacks or any(not _is_positive_int(item) for item in lookbacks):
            errors.append(f"{prefix}.lookback_bars_must_be_positive_int_list")
        if feature.get("availability") != "closed_1h_candle":
            errors.append(f"{prefix}.availability_must_be_closed_1h_candle")
        if feature.get("fit_scope") != "train_only":
            errors.append(f"{prefix}.fit_scope_must_be_train_only")
        if feature.get("target_exclusion") is not True:
            errors.append(f"{prefix}.target_exclusion_must_be_true")
        if feature.get("missingness") not in ALLOWED_MISSINGNESS_POLICIES:
            errors.append(f"{prefix}.missingness_policy_not_allowed")
        if "asof_join" in operator_list:
            if feature.get("join_direction") != "backward":
                errors.append(f"{prefix}.asof_join_direction_must_be_backward")
            if not _has_content(feature.get("timestamp_tolerance")):
                errors.append(f"{prefix}.asof_join_timestamp_tolerance_missing")
            if feature.get("source_timeframe") != DISCOVERY_TIMEFRAME:
                errors.append(f"{prefix}.asof_join_source_timeframe_must_be_1h")
        if _contains_forbidden_token(feature):
            errors.append(f"{prefix}.contains_forbidden_future_token")
    return errors


def proposal_signature(proposal: Mapping[str, Any], *, legacy: bool = False) -> str:
    """Return a topology-aware signature for duplicate/rename detection.

    Free-form prose and numeric thresholds are intentionally excluded.  A
    threshold rename therefore cannot masquerade as a new mechanism.  The
    signature still preserves operator order, feature relationships and graph
    edge endpoints so a rewired mechanism cannot pass as a renamed duplicate.
    ``required_data`` is deliberately excluded: declaring an unused approved
    source is not a new mechanism.
    """

    feature_signature = []
    feature_keys_by_id: dict[str, str] = {}
    features = proposal.get("feature_specs", [])
    if not isinstance(features, list):
        features = []
    for feature in features:
        if not isinstance(feature, Mapping):
            continue
        inputs = feature.get("inputs", [])
        operators = feature.get("operators", [])
        input_values = inputs if isinstance(inputs, list) else []
        operator_values = operators if isinstance(operators, list) else []
        descriptor = {
            "inputs": sorted(
                normalize_required_data(_string(item)) for item in input_values if isinstance(item, str)
            ),
            "operators": [_string(item) for item in operator_values],
            "availability": _string(feature.get("availability")),
            "missingness": _string(feature.get("missingness")),
            "fit_scope": _string(feature.get("fit_scope")),
            "target_exclusion": feature.get("target_exclusion") is True,
            "expected_role": _string(feature.get("expected_role")),
        }
        feature_signature.append(descriptor)
        feature_id = _string(feature.get("feature_id"))
        if feature_id:
            feature_keys_by_id[feature_id] = canonical_payload_sha256(descriptor)
    graph = proposal.get("mechanism_graph", {})
    if isinstance(graph, Mapping):
        nodes = graph.get("nodes", []) if isinstance(graph.get("nodes", []), list) else []
        edges = graph.get("edges", []) if isinstance(graph.get("edges", []), list) else []
        node_descriptors: list[tuple[str, dict[str, Any]]] = []
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            descriptor = {
                key: value
                for key, value in node.items()
                if key not in {"id", "threshold", "thresholds", "lookback", "lookback_bars", "parameters"}
            }
            ref = descriptor.get("ref")
            if isinstance(ref, str) and ref in feature_keys_by_id:
                descriptor["ref"] = {"feature_semantics": feature_keys_by_id[ref]}
            elif node.get("kind") == "feature" and len(feature_keys_by_id) == 1:
                # A renamed feature may leave a legacy graph ref behind.  A
                # feature node has no other legitimate referent in that case.
                descriptor["ref"] = {"feature_semantics": next(iter(feature_keys_by_id.values()))}
            node_descriptors.append((_string(node.get("id")), descriptor))
        ordered_nodes = sorted(
            (descriptor for _, descriptor in node_descriptors),
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        )
        ordered_pairs = sorted(node_descriptors, key=lambda item: json.dumps(item[1], sort_keys=True, default=str))
        canonical_nodes = [
            {"id": f"node_{index}", **descriptor}
            for index, descriptor in enumerate(ordered_nodes)
        ]
        def mapped_edges(order):
            ids = {raw_id: f"node_{index}" for index, (raw_id, _) in enumerate(order)}
            return sorted([
                {key: ids.get(_string(value), _string(value)) if key in {"from", "to"} else value
                 for key, value in edge.items()
                 if key in {"from", "to", "relation", "kind", "condition", "state"}}
                for edge in edges if isinstance(edge, Mapping)
            ], key=lambda item: json.dumps(item, sort_keys=True, default=str))

        canonical_edges = mapped_edges(ordered_pairs)
        if not legacy:
            # Identical descriptors cannot acquire identity from list order.
            # Enumerate only the tied color classes; take the exact least
            # adjacency representation, preserving direction/edge attributes.
            groups = [list(items) for _, items in itertools.groupby(
                ordered_pairs, key=lambda item: json.dumps(item[1], sort_keys=True, default=str))]
            combinations = math.prod(math.factorial(len(group)) for group in groups)
            if combinations > 40320:
                raise ValueError("CAPABILITY_REQUIRED: ambiguous mechanism graph exceeds canonicalization budget")
            canonical_edges = min(
                (mapped_edges(list(itertools.chain.from_iterable(order)))
                 for order in itertools.product(*(itertools.permutations(group) for group in groups))),
                key=lambda value: json.dumps(value, sort_keys=True, default=str),
                default=[],
            )
        graph = {
            "nodes": canonical_nodes,
            "edges": canonical_edges,
            "side": _string(graph.get("side")),
        }
    else:
        graph = {}
    payload = {
        "feature_signature": sorted(
            feature_signature,
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        ),
        "mechanism_graph": graph,
    }
    payload["feature_signature"] = sorted(
        feature_signature,
        key=lambda item: json.dumps(item, sort_keys=True, default=str),
    )
    return canonical_payload_sha256(payload)


def proposal_content_hash(proposal: Mapping[str, Any]) -> str:
    """Return the exact proposal hash; unlike the semantic signature it includes thresholds."""

    return canonical_payload_sha256(dict(proposal))


def verify_evidence_reference(
    evidence_ref: Mapping[str, Any],
    *,
    trusted_roots: Iterable[str | Path],
) -> tuple[bool, str]:
    """Verify that a transition evidence reference points to an unchanged artifact."""

    artifact_path = evidence_ref.get("artifact_path")
    if not isinstance(artifact_path, (str, Path)):
        return False, "evidence_artifact_path_missing"
    raw_path = Path(artifact_path)
    cursor = raw_path
    while cursor != cursor.parent:
        if cursor.is_symlink():
            return False, "evidence_artifact_contains_symlink"
        cursor = cursor.parent
    path = raw_path.resolve()
    if not path.is_file() or path.is_symlink():
        return False, "evidence_artifact_not_regular_file"
    roots = [Path(root).resolve() for root in trusted_roots]
    if not roots:
        return False, "trusted_evidence_roots_missing"
    if not any(_is_relative_to(path, root) for root in roots):
        return False, "evidence_artifact_outside_trusted_root"
    expected = _string(evidence_ref.get("artifact_hash"))
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        return False, "transition_evidence_ref_hash_invalid"
    if file_sha256(path) != expected:
        return False, "evidence_artifact_hash_mismatch"
    return True, "EVIDENCE_REFERENCE_VERIFIED"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _validate_novelty(proposal: Mapping[str, Any], existing_signatures: Iterable[str]) -> list[str]:
    errors: list[str] = []
    novelty_type = _string(proposal.get("novelty_type"))
    if novelty_type not in ALLOWED_NOVELTY_TYPES:
        errors.append("novelty_type_not_admissible")
    for field in ("novelty_claim", "distinct_failure_mode"):
        if not _has_content(proposal.get(field)):
            errors.append(f"{field}_missing")
    if novelty_type in {"new_observable", "new_data_contract"} and not _has_content(proposal.get("novelty_source")):
        errors.append("novelty_source_missing")
    graph = proposal.get("mechanism_graph")
    if not isinstance(graph, Mapping) or not isinstance(graph.get("nodes"), list) or len(graph["nodes"]) < 2:
        errors.append("mechanism_graph_requires_two_nodes")
    elif any(not isinstance(node, Mapping) or not _is_safe_id(node.get("id")) for node in graph["nodes"]):
        errors.append("mechanism_graph_node_ids_invalid")
    else:
        node_ids = [node["id"] for node in graph["nodes"]]
        if len(set(node_ids)) != len(node_ids):
            errors.append("mechanism_graph_node_ids_not_unique")
        edges = graph.get("edges")
        if not isinstance(edges, list) or any(
            not isinstance(edge, Mapping) or edge.get("from") not in node_ids or edge.get("to") not in node_ids
            for edge in edges
        ):
            errors.append("mechanism_graph_edge_endpoints_invalid")
    try:
        signature = proposal_signature(proposal)
    except ValueError as exc:
        errors.append(str(exc))
        return errors
    if signature in set(existing_signatures or ()):
        errors.append("duplicate_mechanism_signature")
    return errors


def _validate_lineage(proposal: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    lineage = proposal.get("lineage")
    if not isinstance(lineage, Mapping):
        return ["lineage_missing_or_invalid"]
    required = (
        "data_snapshot_id",
        "feature_registry_hash",
        "evaluator_contract_hash",
        "cost_model_hash",
        "execution_profile_hash",
    )
    for field in required:
        if not _has_content(lineage.get(field)):
            errors.append(f"lineage.{field}_missing")
    return errors


def _validate_holdout_policy(proposal: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    policy = proposal.get("holdout_policy")
    if not isinstance(policy, Mapping):
        return ["holdout_policy_missing_or_invalid"]
    if policy.get("discovery_access") is not False:
        errors.append("holdout_discovery_access_must_be_false")
    if policy.get("metrics_access") is not False:
        errors.append("holdout_metrics_access_must_be_false")
    if policy.get("one_shot") is not True:
        errors.append("holdout_one_shot_must_be_true")
    if policy.get("retune_after_release") is not False:
        errors.append("holdout_retune_after_release_must_be_false")
    return errors


def _validate_split_manifest(proposal: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    split = proposal.get("split_manifest")
    if not isinstance(split, Mapping):
        return ["split_manifest_missing_or_invalid"]
    required = ("development_end", "selection_end", "holdout_start", "holdout_end", "embargo")
    for field in required:
        if not _has_content(split.get(field)):
            errors.append(f"split_manifest.{field}_missing")
    parsed: dict[str, datetime] = {}
    for field in required[:4]:
        value = split.get(field)
        if not isinstance(value, str):
            continue
        try:
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            errors.append(f"split_manifest.{field}_invalid_timestamp")
            continue
        if timestamp.tzinfo is None:
            errors.append(f"split_manifest.{field}_timezone_required")
        else:
            parsed[field] = timestamp
    if len(parsed) == 4:
        if not parsed["development_end"] < parsed["selection_end"]:
            errors.append("split_manifest_development_must_precede_selection")
        if not parsed["selection_end"] <= parsed["holdout_start"]:
            errors.append("split_manifest_selection_must_precede_holdout")
        if not parsed["holdout_start"] < parsed["holdout_end"]:
            errors.append("split_manifest_holdout_must_have_positive_duration")
    embargo = split.get("embargo")
    embargo_match = (
        re.fullmatch(r"([1-9][0-9]*(?:\.[0-9]+)?)([mhd])", embargo.lower())
        if isinstance(embargo, str)
        else None
    )
    if embargo_match is None:
        errors.append("split_manifest_embargo_must_be_positive_duration")
    elif len(parsed) == 4 and parsed["selection_end"] + _duration_to_timedelta(embargo_match) > parsed["holdout_start"]:
        errors.append("split_manifest_embargo_exceeds_selection_holdout_gap")
    return errors


def _duration_to_timedelta(match: re.Match[str]):
    from datetime import timedelta

    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "m":
        return timedelta(minutes=amount)
    if unit == "h":
        return timedelta(hours=amount)
    return timedelta(days=amount)


def validate_discovery_proposal(
    proposal: Mapping[str, Any],
    *,
    existing_signatures: Iterable[str] = (),
) -> DiscoveryValidation:
    """Validate a quarantined proposal without executing any research code."""

    errors: list[str] = []
    if not isinstance(proposal, Mapping):
        return DiscoveryValidation(False, ("proposal_must_be_object",))
    missing = [field for field in REQUIRED_DISCOVERY_FIELDS if not _has_content(proposal.get(field))]
    errors.extend(f"missing:{field}" for field in missing)
    if proposal.get("schema_version") != DISCOVERY_SCHEMA_VERSION:
        errors.append("schema_version_mismatch")
    if not _is_safe_id(proposal.get("proposal_id")):
        errors.append("proposal_id_must_be_safe_identifier")
    if not _is_safe_id(proposal.get("campaign_id")):
        errors.append("campaign_id_must_be_safe_identifier")
    state = _string(proposal.get("state"))
    if state not in {item.value for item in DiscoveryState}:
        errors.append("state_unknown")
    elif state not in {DiscoveryState.IDEA.value, DiscoveryState.DISCOVERY_PROPOSAL.value}:
        errors.append("state_not_admissible_for_discovery_input")
    if proposal.get("timeframe") != DISCOVERY_TIMEFRAME:
        errors.append("discovery_timeframe_must_be_1h")
    symbols = _normalized_symbols(proposal.get("symbols"))
    if not symbols:
        errors.append("symbols_missing_or_invalid")
    elif not set(symbols).issubset(DISCOVERY_SYMBOLS):
        errors.append("symbols_outside_btc_eth_sol_scope")
    if proposal.get("research_only") is not True:
        errors.append("research_only_must_be_true")
    if proposal.get("live_eligibility") != LIVE_INELIGIBLE:
        errors.append("live_eligibility_must_be_live_ineligible")
    required_data = proposal.get("required_data")
    if not isinstance(required_data, list) or not required_data or any(not isinstance(item, str) for item in required_data):
        errors.append("required_data_missing_or_invalid")
    else:
        normalized_data = {normalize_required_data(item) for item in required_data}
        errors.extend(f"unapproved_required_data:{item}" for item in sorted(normalized_data - APPROVED_DISCOVERY_DATA))
        if _contains_forbidden_token(required_data):
            errors.append("required_data_contains_forbidden_future_token")
    if _contains_forbidden_token(proposal.get("mechanism_graph")):
        errors.append("mechanism_graph_contains_forbidden_future_token")
    budget = proposal.get("research_budget")
    if not isinstance(budget, Mapping):
        errors.append("research_budget_missing_or_invalid")
    else:
        for field in ("max_proposals", "max_refinements", "max_feature_templates"):
            if not _is_positive_int(budget.get(field)):
                errors.append(f"research_budget.{field}_must_be_positive_int")
        if _is_positive_int(budget.get("max_proposals")) and budget["max_proposals"] > MAX_PILOT_PROPOSALS:
            errors.append("research_budget.max_proposals_exceeds_pilot_budget")
        if _is_positive_int(budget.get("max_refinements")) and budget["max_refinements"] > MAX_PILOT_REFINEMENTS:
            errors.append("research_budget.max_refinements_exceeds_pilot_budget")
        if _is_positive_int(budget.get("max_feature_templates")) and budget["max_feature_templates"] > MAX_PILOT_FEATURE_TEMPLATES:
            errors.append("research_budget.max_feature_templates_exceeds_pilot_budget")
    errors.extend(_validate_feature_specs(proposal.get("feature_specs")))
    errors.extend(_validate_novelty(proposal, existing_signatures))
    errors.extend(_validate_lineage(proposal))
    errors.extend(_validate_split_manifest(proposal))
    errors.extend(_validate_holdout_policy(proposal))
    proposal_hash = proposal_content_hash(proposal) if not errors else None
    return DiscoveryValidation(not errors, tuple(dict.fromkeys(errors)), proposal_hash=proposal_hash)


def validate_state_transition(
    current_state: str,
    target_state: str,
    *,
    evidence: Mapping[str, Any] | None = None,
    live_eligibility: str | None = None,
    trusted_evidence_roots: Iterable[str | Path] = (),
) -> tuple[bool, tuple[str, ...]]:
    """Validate a state change and require explicit evidence for promotion."""

    current = _string(current_state)
    target = _string(target_state)
    errors: list[str] = []
    if current not in _STATE_TRANSITIONS:
        errors.append("unknown_current_state")
    elif target not in _STATE_TRANSITIONS[current]:
        errors.append("state_transition_not_allowed")
    required = _TRANSITION_EVIDENCE.get(target, ())
    if evidence is None:
        evidence = {}
    elif not isinstance(evidence, Mapping):
        errors.append("transition_evidence_must_be_mapping")
        evidence = {}
    for key in required:
        if evidence.get(key) is not True:
            errors.append(f"transition_evidence_missing:{key}")
    if live_eligibility is not None and live_eligibility != LIVE_INELIGIBLE:
        errors.append("live_eligibility_must_be_live_ineligible")
    if target == DiscoveryState.SHADOW_OBSERVATION.value and live_eligibility != LIVE_INELIGIBLE:
        errors.append("shadow_requires_live_ineligible")
    if target in _TRANSITION_EVIDENCE:
        evidence_ref = evidence.get("evidence_ref") if isinstance(evidence, Mapping) else None
        if not isinstance(evidence_ref, Mapping):
            errors.append("transition_evidence_ref_missing")
        else:
            for field in ("artifact_id", "artifact_hash", "artifact_type", "authority"):
                if not _has_content(evidence_ref.get(field)):
                    errors.append(f"transition_evidence_ref_missing:{field}")
            artifact_hash = _string(evidence_ref.get("artifact_hash"))
            if artifact_hash and not re.fullmatch(r"[0-9a-fA-F]{64}", artifact_hash):
                errors.append("transition_evidence_ref_hash_invalid")
            expected_authorities = _EXPECTED_AUTHORITIES.get(target, frozenset())
            if expected_authorities and _string(evidence_ref.get("authority")) not in expected_authorities:
                errors.append("transition_evidence_ref_authority_invalid")
            if target in _TRUSTED_EVIDENCE_STATES:
                verified, reason = verify_evidence_reference(evidence_ref, trusted_roots=trusted_evidence_roots)
                if not verified:
                    errors.append(reason)
    return not errors, tuple(errors)


def transition_proposal(
    proposal: Mapping[str, Any],
    target_state: str,
    *,
    evidence: Mapping[str, Any] | None = None,
    trusted_evidence_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Return a new proposal state; never mutate the caller's proposal."""

    current = _string(proposal.get("state"))
    history = proposal.get("state_history", []) or []
    if not isinstance(history, list):
        raise ValueError("state_history_must_be_list")
    if history and (not isinstance(history[-1], Mapping) or _string(history[-1].get("to")) != current):
        raise ValueError("state_history_does_not_match_current_state")
    valid, errors = validate_state_transition(
        current,
        target_state,
        evidence=evidence,
        live_eligibility=(
            _string(proposal.get("live_eligibility"))
            if proposal.get("live_eligibility") is not None
            else None
        ),
        trusted_evidence_roots=trusted_evidence_roots,
    )
    if not valid:
        raise ValueError(";".join(errors))
    updated = dict(proposal)
    updated["state"] = _string(target_state)
    history = list(history)
    history.append(
        {
            "from": current,
            "to": _string(target_state),
            "evidence": dict(evidence or {}),
            "evidence_hash": canonical_payload_sha256(evidence or {}),
        }
    )
    updated["state_history"] = history
    return updated


def validate_quarantine_path(path: str | Path, quarantine_root: str | Path | None = None) -> Path:
    """Reject writes outside the discovery quarantine namespace."""

    raw_root = Path(quarantine_root or DEFAULT_QUARANTINE_ROOT)
    raw_candidate = Path(path)
    cursor = raw_candidate
    while cursor != cursor.parent:
        if cursor.is_symlink():
            raise ValueError("quarantine_path_contains_symlink")
        cursor = cursor.parent
    root = raw_root.resolve()
    candidate = raw_candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("path_outside_discovery_quarantine") from exc
    if candidate == root:
        raise ValueError("quarantine_path_must_name_an_artifact")
    if candidate.suffix.lower() != ".json":
        raise ValueError("quarantine_artifact_must_be_json")
    cursor = candidate.parent
    while cursor != root and cursor != cursor.parent:
        if cursor.exists() and cursor.is_symlink():
            raise ValueError("quarantine_path_contains_symlink")
        cursor = cursor.parent
    return candidate


def build_discovery_manifest(
    proposal: Mapping[str, Any],
    *,
    source_hashes: Mapping[str, str],
    evaluator_contract_hash: str,
    data_snapshot_id: str,
    split_manifest_hash: str,
    cost_model_hash: str,
    execution_profile_hash: str,
    feature_registry_hash: str,
    campaign_limits: Mapping[str, int] | None = None,
    campaign_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic, research-only manifest for a proposal run."""

    required_hashes = {
        "evaluator_contract_hash": evaluator_contract_hash,
        "data_snapshot_id": data_snapshot_id,
        "split_manifest_hash": split_manifest_hash,
        "cost_model_hash": cost_model_hash,
        "execution_profile_hash": execution_profile_hash,
        "feature_registry_hash": feature_registry_hash,
    }
    if any(not _has_content(value) for value in required_hashes.values()):
        raise ValueError("manifest_requires_complete_lineage")
    if not _is_safe_id(proposal.get("proposal_id")) or not _is_safe_id(proposal.get("campaign_id")):
        raise ValueError("manifest_requires_proposal_and_campaign_id")
    if _string(proposal.get("schema_version")) != DISCOVERY_SCHEMA_VERSION:
        raise ValueError("manifest_proposal_schema_mismatch")
    if _string(proposal.get("live_eligibility")) != LIVE_INELIGIBLE:
        raise ValueError("manifest_requires_live_ineligible_proposal")
    if proposal.get("research_only") is not True:
        raise ValueError("manifest_requires_research_only_proposal")
    if (
        not isinstance(source_hashes, Mapping)
        or not source_hashes
        or any(not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value) for value in source_hashes.values())
    ):
        raise ValueError("manifest_requires_source_hashes")
    manifest = {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "proposal_id": _string(proposal.get("proposal_id")),
        "campaign_id": _string(proposal.get("campaign_id")),
        "proposal_hash": canonical_payload_sha256(proposal),
        "proposal_signature": proposal_signature(proposal),
        "proposal_signature_version": PROPOSAL_SIGNATURE_VERSION,
        "source_hashes": {str(key): str(value) for key, value in sorted(source_hashes.items())},
        "lineage": {
            "evaluator_contract_hash": str(evaluator_contract_hash),
            "data_snapshot_id": str(data_snapshot_id),
            "split_manifest_hash": str(split_manifest_hash),
            "cost_model_hash": str(cost_model_hash),
            "execution_profile_hash": str(execution_profile_hash),
            "feature_registry_hash": str(feature_registry_hash),
        },
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "live_eligibility": LIVE_INELIGIBLE,
        "holdout_access": "SEALED_FROM_DISCOVERY",
        "promotion_writes": False,
    }
    if campaign_limits is not None:
        manifest["campaign_limits"] = {str(key): int(value) for key, value in sorted(campaign_limits.items())}
    if campaign_fingerprint is not None:
        manifest["campaign_fingerprint"] = str(campaign_fingerprint)
    manifest["manifest_hash"] = canonical_payload_sha256(manifest)
    return manifest


def write_discovery_manifest(
    path: str | Path,
    manifest: Mapping[str, Any],
    *,
    quarantine_root: str | Path | None = None,
    allow_test_root: bool = False,
) -> Path:
    """Write a manifest only inside quarantine with create-only semantics.

    The temporary file is hard-linked into place instead of using
    ``os.replace``.  That makes the first writer win even when two intake
    processes race; an existing manifest can never be overwritten.
    """

    root = Path(quarantine_root or DEFAULT_QUARANTINE_ROOT).resolve()
    if quarantine_root is not None and root != DEFAULT_QUARANTINE_ROOT.resolve() and not allow_test_root:
        raise ValueError("quarantine_root_must_be_trusted_default")
    target = validate_quarantine_path(path, root)
    if target.exists() or target.is_symlink():
        raise FileExistsError("discovery_manifest_is_immutable")
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest_must_be_mapping")
    unknown_fields = set(manifest) - _DISCOVERY_MANIFEST_FIELDS
    if unknown_fields:
        raise ValueError("manifest_contains_unknown_field:" + ",".join(sorted(map(str, unknown_fields))))
    required_flags = {
        "schema_version": DISCOVERY_SCHEMA_VERSION,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "live_eligibility": LIVE_INELIGIBLE,
        "holdout_access": "SEALED_FROM_DISCOVERY",
        "promotion_writes": False,
    }
    for field, expected in required_flags.items():
        if manifest.get(field) != expected:
            raise ValueError(f"manifest_safety_flag_invalid:{field}")
    supplied_hash = manifest.get("manifest_hash")
    without_hash = dict(manifest)
    without_hash.pop("manifest_hash", None)
    if not isinstance(supplied_hash, str) or not _SHA256_PATTERN.fullmatch(supplied_hash) or supplied_hash != canonical_payload_sha256(without_hash):
        raise ValueError("manifest_hash_invalid")
    for field in ("proposal_hash", "proposal_signature"):
        if not isinstance(manifest.get(field), str) or not _SHA256_PATTERN.fullmatch(manifest[field]):
            raise ValueError(f"manifest_{field}_invalid")
    if manifest.get("proposal_signature_version") not in {None, PROPOSAL_SIGNATURE_VERSION}:
        raise ValueError("manifest_proposal_signature_version_invalid")
    source_hashes = manifest.get("source_hashes")
    if (
        not isinstance(source_hashes, Mapping)
        or not source_hashes
        or any(not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value) for value in source_hashes.values())
    ):
        raise ValueError("manifest_source_hashes_invalid")
    campaign_limits = manifest.get("campaign_limits")
    campaign_fingerprint = manifest.get("campaign_fingerprint")
    if campaign_limits is not None or campaign_fingerprint is not None:
        if not isinstance(campaign_limits, Mapping) or set(campaign_limits) != {
            "max_proposals", "max_refinements", "max_feature_templates"
        }:
            raise ValueError("manifest_campaign_limits_invalid")
        if any(not _is_positive_int(value) for value in campaign_limits.values()):
            raise ValueError("manifest_campaign_limits_invalid")
        if not isinstance(campaign_fingerprint, str) or not _SHA256_PATTERN.fullmatch(campaign_fingerprint):
            raise ValueError("manifest_campaign_fingerprint_invalid")
    lineage = manifest.get("lineage")
    if not isinstance(lineage, Mapping) or any(not _has_content(lineage.get(key)) for key in (
        "evaluator_contract_hash", "data_snapshot_id", "split_manifest_hash", "cost_model_hash", "execution_profile_hash", "feature_registry_hash"
    )):
        raise ValueError("manifest_lineage_incomplete")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink():
        raise ValueError("quarantine_parent_must_not_be_symlink")
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        handle.write(json.dumps(dict(manifest), ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise FileExistsError("discovery_manifest_is_immutable") from exc
    except Exception:
        try:
            handle.close()
        except Exception:
            pass
        temporary.unlink(missing_ok=True)
        raise
    finally:
        try:
            handle.close()
        except Exception:
            pass
        temporary.unlink(missing_ok=True)
    return target
