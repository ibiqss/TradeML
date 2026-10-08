# -*- coding: utf-8 -*-
"""Versioned contracts for the research -> shadow pipeline.

This module is deliberately side-effect free.  Research runners, validation,
shadow startup and the dashboard all consume the same serializable objects;
none of them infer lineage from filenames or free-form report text.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable


PIPELINE_SCHEMA_VERSION = "tradebotu_pipeline_contract_v1"


class _FrozenJSONDict(dict):
    """A JSON-serializable dict that rejects ordinary mutation."""

    def __init__(self, values=()):
        dict.__init__(self, ((key, _freeze_json_value(value)) for key, value in dict(values).items()))

    @staticmethod
    def _immutable(*_args, **_kwargs):
        raise TypeError("immutable JSON mapping")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable

    def __deepcopy__(self, _memo):
        return self


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _FrozenJSONDict(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"unsupported value in immutable JSON mapping: {type(value).__name__}")

# A shadow bundle is an executable observation contract, not just a signal
# description.  Keep these fields explicit so a profitable-looking research
# report cannot bypass risk, exit, portfolio or data policies.
STRATEGY_POLICY_FIELDS: dict[str, tuple[str, ...]] = {
    "entry_policy": ("signal_source", "entry_rule", "timeframe"),
    "exit_policy": (
        "type",
        "max_horizon_bars",
        "stop_policy",
        "target_policy",
        "stop_atr_mult",
        "target_rr",
        "time_stop_bars",
        "same_bar_priority",
    ),
    "risk_policy": (
        "sizing_mode",
        "leverage",
        "max_loss_pct",
        "max_symbol_exposure",
        "max_sleeve_exposure",
    ),
    "portfolio_policy": ("max_positions_per_symbol", "reentry_cooldown_bars", "conflict_policy"),
    "data_policy": ("required_context", "stale_policy", "gap_policy"),
    "execution_policy": ("fee_bps_per_side", "slippage_bps_per_side", "scenario", "live_execution_enabled"),
}

PIPELINE_STATUSES = {
    "RESEARCH_PRODUCED",
    "VALIDATION_FAILED",
    "RESEARCH_MORE",
    "SHADOW_OBSERVATION_ALLOWED",
    "SHADOW_RUNNING",
    "SHADOW_PAUSED",
    "SHADOW_EXPIRED",
    "NON_COMPARABLE",
    "LIVE_INELIGIBLE",
}

_STATUS_TRANSITIONS: dict[str, set[str]] = {
    "RESEARCH_PRODUCED": {"VALIDATION_FAILED", "RESEARCH_MORE", "SHADOW_OBSERVATION_ALLOWED", "NON_COMPARABLE"},
    "VALIDATION_FAILED": {"RESEARCH_MORE", "SHADOW_OBSERVATION_ALLOWED", "NON_COMPARABLE"},
    "RESEARCH_MORE": {"RESEARCH_PRODUCED", "VALIDATION_FAILED", "SHADOW_OBSERVATION_ALLOWED", "NON_COMPARABLE"},
    "SHADOW_OBSERVATION_ALLOWED": {"SHADOW_RUNNING", "SHADOW_PAUSED", "SHADOW_EXPIRED", "NON_COMPARABLE", "LIVE_INELIGIBLE"},
    "SHADOW_RUNNING": {"SHADOW_PAUSED", "SHADOW_EXPIRED", "NON_COMPARABLE", "LIVE_INELIGIBLE"},
    "SHADOW_PAUSED": {"SHADOW_RUNNING", "SHADOW_EXPIRED", "NON_COMPARABLE", "LIVE_INELIGIBLE"},
    "SHADOW_EXPIRED": {"RESEARCH_MORE", "RESEARCH_PRODUCED", "LIVE_INELIGIBLE"},
    "NON_COMPARABLE": {"RESEARCH_MORE", "RESEARCH_PRODUCED", "LIVE_INELIGIBLE"},
    "LIVE_INELIGIBLE": {"RESEARCH_MORE", "RESEARCH_PRODUCED"},
}


def status_transition_allowed(current: str, target: str) -> bool:
    current, target = str(current), str(target)
    if current not in PIPELINE_STATUSES or target not in PIPELINE_STATUSES:
        return False
    if current == target:
        return True
    return target in _STATUS_TRANSITIONS.get(current, set())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(value: Any) -> str:
    # JSON ``NaN``/``Infinity`` tokens are non-standard and can make two
    # runtimes disagree about the bytes represented by the same contract.
    # A non-finite value must fail before it becomes an identity hash.
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def strategy_policy_completeness(parameters: dict[str, Any] | None) -> dict[str, Any]:
    """Validate the operational part of a strategy bundle.

    Research may still emit an incomplete hypothesis, but the shadow boundary
    must reject it.  Empty values are treated as missing; explicit ``False`` or
    zero values remain valid policy values.
    """

    payload = parameters if isinstance(parameters, dict) else {}
    missing: list[str] = []
    for section, fields in STRATEGY_POLICY_FIELDS.items():
        value = payload.get(section)
        if not isinstance(value, dict):
            missing.append(section)
            continue
        for field_name in fields:
            # Structural exits use an explicit market-structure level and ATR
            # buffer; an ATR-multiple stop is intentionally not part of that
            # contract.  Keep legacy bundles strict while allowing the new
            # structural-plus-time policy to omit the unused field.
            if (
                section == "exit_policy"
                and field_name == "stop_atr_mult"
                and str(value.get("stop_policy", "")).lower() in {
                    "structural_plus_time",
                    "structural_time",
                    "structural",
                    "protective_fixed_bps",
                    "fixed_bps",
                }
            ):
                if str(value.get("stop_policy", "")).lower() in {"protective_fixed_bps", "fixed_bps"}:
                    try:
                        if float(value.get("stop_bps", 0.0)) <= 0:
                            missing.append("exit_policy.stop_bps")
                    except (TypeError, ValueError):
                        missing.append("exit_policy.stop_bps")
                continue
            if field_name not in value or value[field_name] is None or value[field_name] == "":
                missing.append(f"{section}.{field_name}")
    return {
        "complete": not missing,
        "required_sections": list(STRATEGY_POLICY_FIELDS),
        "missing_fields": missing,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        value = result.stdout.strip()
        return value or None
    except Exception:
        return None


def _tabular_metadata(path: Path) -> dict[str, Any]:
    """Collect optional parquet/csv metadata without making pandas mandatory."""

    result: dict[str, Any] = {}
    if path.suffix.lower() not in {".parquet", ".csv", ".feather"}:
        return result
    try:
        import pandas as pd

        frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
        result["row_count"] = int(len(frame))
        result["columns"] = [str(column) for column in frame.columns]
        for candidate in ("signal_time", "entry_time", "exit_time", "timestamp"):
            if candidate in frame.columns:
                values = pd.to_datetime(frame[candidate], utc=True, errors="coerce").dropna()
                if len(values):
                    result.setdefault("time_range", {})[candidate] = {
                        "min": values.min().isoformat(),
                        "max": values.max().isoformat(),
                    }
    except Exception as exc:
        result["metadata_error"] = type(exc).__name__
    return result


@dataclass(frozen=True)
class ArtifactRecord:
    path: str
    kind: str
    schema_version: str | None
    sha256: str | None
    byte_size: int
    modified_at: str | None
    readable: bool
    row_count: int | None = None
    columns: tuple[str, ...] = ()
    time_range: dict[str, Any] = field(default_factory=dict)
    metadata_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["columns"] = list(self.columns)
        return value


def describe_artifact(root: str | Path, path: str | Path, *, kind: str = "artifact") -> ArtifactRecord:
    root_path = Path(root).resolve()
    item = Path(path).resolve()
    relative = item.relative_to(root_path).as_posix() if item.is_relative_to(root_path) else str(item)
    schema_version: str | None = None
    readable = False
    metadata: dict[str, Any] = {}
    try:
        stat = item.stat()
        modified_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
        byte_size = int(stat.st_size)
        digest = sha256_file(item)
        if item.suffix.lower() == ".json":
            payload = json.loads(item.read_text(encoding="utf-8"))
            readable = True
            if isinstance(payload, dict):
                schema_version = str(payload.get("schema_version")) if payload.get("schema_version") else None
        elif item.suffix.lower() in {".jsonl", ".parquet", ".csv", ".feather"}:
            readable = True
        metadata = _tabular_metadata(item)
    except Exception as exc:
        try:
            stat = item.stat()
            modified_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
            byte_size = int(stat.st_size)
        except OSError:
            modified_at, byte_size = None, 0
        digest = None
        metadata = {"metadata_error": type(exc).__name__}
    return ArtifactRecord(
        path=relative,
        kind=kind,
        schema_version=schema_version,
        sha256=digest,
        byte_size=byte_size,
        modified_at=modified_at,
        readable=readable,
        row_count=metadata.get("row_count"),
        columns=tuple(metadata.get("columns", ())),
        time_range=metadata.get("time_range", {}),
        metadata_error=metadata.get("metadata_error"),
    )


@dataclass(frozen=True)
class ExecutionProfile:
    profile_id: str = "closed_candle_next_open_fixed_horizon_v1"
    timeframe: str = "1h"
    timezone: str = "UTC"
    signal_on_closed_candle: bool = True
    entry_rule: str = "signal_N_to_next_candle_N_plus_1_open"
    horizon_bars: int = 72
    exit_index_rule: str = "entry_index_plus_horizon_minus_1"
    same_bar_priority: str = "stop_before_target"
    fee_bps_per_side: float = 5.0
    slippage_bps_per_side: float = 5.0
    stress_bps: float = 0.0
    leverage: float = 1.0
    sizing_mode: str = "fixed_notional"
    pnl_units: str = "gross_return_bps_net_return_bps_wallet_pnl_usdt"
    required_context: tuple[str, ...] = ()
    # Explicitly versioned execution latency.  Zero is the canonical
    # closed-candle N -> N+1 open contract; non-zero values are research
    # controls and cannot be shadowed unless the bundle carries the same value.
    entry_latency_bars: int = 0

    def validate(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if not self.profile_id.strip():
            errors.append("profile_id_missing")
        if not self.timeframe.strip():
            errors.append("timeframe_missing")
        if type(self.horizon_bars) is not int or self.horizon_bars <= 0:
            errors.append("horizon_bars_invalid")
        if self.entry_rule != "signal_N_to_next_candle_N_plus_1_open":
            errors.append("entry_rule_not_supported")
        if self.exit_index_rule != "entry_index_plus_horizon_minus_1":
            errors.append("exit_index_rule_not_supported")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (self.fee_bps_per_side, self.slippage_bps_per_side, self.stress_bps)):
            errors.append("costs_must_be_non_negative")
        if type(self.leverage) not in (int, float) or not math.isfinite(self.leverage) or self.leverage <= 0:
            errors.append("leverage_invalid")
        if type(self.entry_latency_bars) is not int or self.entry_latency_bars < 0:
            errors.append("entry_latency_invalid")
        if self.signal_on_closed_candle is not True:
            errors.append("closed_candle_required")
        if self.same_bar_priority != "stop_before_target":
            errors.append("same_bar_priority_unsupported")
        if self.timezone != "UTC":
            errors.append("timezone_unsupported")
        return not errors, errors

    def expected_entry_index(self, signal_index: int) -> int:
        return int(signal_index) + 1 + int(self.entry_latency_bars)

    def expected_exit_index(self, signal_index: int) -> int:
        return self.expected_entry_index(signal_index) + int(self.horizon_bars) - 1

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["required_context"] = list(self.required_context)
        value["profile_hash"] = canonical_hash(value)
        return value


@dataclass(frozen=True)
class NativeDiagnosticExecutionProfile(ExecutionProfile):
    """Explicit raw-engine diagnostic profile; never a runtime risk policy.

    Kept in a separate encoding so the legacy ExecutionProfile bytes and
    hashes do not change. The native timing is not relabeled as the generic
    entry+horizon-1 contract.
    """
    native_execution_contract: dict[str, Any] = field(default_factory=dict)
    exit_index_rule: str = "entry_index_plus_horizon"

    def __post_init__(self) -> None:
        object.__setattr__(self, "native_execution_contract", _freeze_json_value(self.native_execution_contract))

    @classmethod
    def from_contract(cls, profile_id: str, contract: dict[str, Any]):
        value = deepcopy(contract)
        return cls(profile_id=profile_id, horizon_bars=value["horizon"],
            entry_latency_bars=value["delay"],
            fee_bps_per_side=value.get("fee_bps_per_side", 5.0),
            slippage_bps_per_side=value.get("slippage_bps_per_side", 5.0),
            native_execution_contract=value)

    def validate(self) -> tuple[bool, list[str]]:
        # Reuse common validation without changing the legacy timing contract.
        common = ExecutionProfile(**{
            name: getattr(self, name) for name in ExecutionProfile.__dataclass_fields__
        })
        _, errors = replace(common, exit_index_rule="entry_index_plus_horizon_minus_1").validate()
        if self.exit_index_rule != "entry_index_plus_horizon":
            errors.append("native_exit_index_rule_not_supported")
        contract = self.native_execution_contract
        if (not isinstance(contract, dict) or contract.get("side") not in {"LONG", "SHORT"}
                or contract.get("horizon") != self.horizon_bars
                or contract.get("delay") != self.entry_latency_bars
                or contract.get("fee_bps_per_side", 5.0) != self.fee_bps_per_side
                or contract.get("slippage_bps_per_side", 5.0) != self.slippage_bps_per_side
                or contract.get("exit_mode") != "next_open"
                or contract.get("funding_model") != "excluded_raw_diagnostic"):
            errors.append("native_diagnostic_execution_contract_mismatch")
        if self.leverage != 1.0 or self.sizing_mode != "fixed_notional":
            errors.append("native_diagnostic_cannot_select_runtime_risk")
        return not errors, errors

    def expected_exit_index(self, signal_index: int) -> int:
        return self.expected_entry_index(signal_index) + self.horizon_bars

    def to_dict(self) -> dict[str, Any]:
        # Frozen nested lists are tuples internally, but persisted JSON must
        # round-trip as ordinary lists (e.g. protective exit conditions).
        value = json.loads(json.dumps(asdict(self), allow_nan=False))
        value["required_context"] = list(self.required_context)
        value.update(schema_version="registered_native_diagnostic_profile_v1",
                     risk_status="diagnostic_only", exit_index_rule="entry_index_plus_horizon")
        value["profile_hash"] = canonical_hash(value)
        return value


def validate_native_diagnostic_profile(profile: dict[str, Any], parameters: dict[str, Any]) -> bool:
    """Recognize the exact frozen diagnostic encoding, never runtime authority."""
    try:
        expected = NativeDiagnosticExecutionProfile.from_contract(
            profile["profile_id"], parameters["execution_contract"])
        return expected.validate()[0] and expected.to_dict() == profile
    except (KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class ResearchRun:
    run_id: str
    candidate_id: str
    candidate_version: str
    blueprint_hash: str
    code_revision: str | None
    data_snapshot_id: str
    context_snapshot_id: str | None
    execution_profile_id: str
    parameter_hash: str
    artifacts: tuple[ArtifactRecord, ...]
    scope: str
    scenario: str
    engine: str
    generated_at: str
    as_of: str | None
    status: str = "RESEARCH_PRODUCED"
    execution_profile_hash: str | None = None
    governance_gates: dict[str, Any] = field(default_factory=dict)
    # Retain the structured registered scope alongside the legacy display
    # label.  The label is not sufficient to prevent packaging a different
    # symbol universe under an otherwise valid run identity.
    registered_scope: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.governance_gates, Mapping):
            raise ValueError("research_run_governance_gates_must_be_mapping")
        frozen_gates = _freeze_json_value(self.governance_gates)
        if not isinstance(frozen_gates, _FrozenJSONDict):
            raise ValueError("research_run_governance_gates_must_be_mapping")
        object.__setattr__(self, "governance_gates", frozen_gates)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["artifacts"] = [item.to_dict() for item in self.artifacts]
        # Keep the dataclass names stable for existing adapters while exposing
        # the explicit lineage names consumed by the dashboard and server
        # release validator.
        value["code_version"] = value.get("code_revision")
        value["input_data_snapshot_id"] = value.get("data_snapshot_id")
        value["feature_snapshot_id"] = value.get("context_snapshot_id")
        starts: list[str] = []
        ends: list[str] = []
        for artifact in self.artifacts:
            for bounds in (artifact.time_range or {}).values():
                if not isinstance(bounds, dict):
                    continue
                if bounds.get("min"):
                    starts.append(str(bounds["min"]))
                if bounds.get("max"):
                    ends.append(str(bounds["max"]))
        value["signal_start"] = min(starts) if starts else None
        value["signal_end"] = max(ends) if ends else None
        value["provenance_complete"] = bool(
            value.get("code_revision")
            and value.get("data_snapshot_id")
            and value.get("context_snapshot_id")
            and value.get("signal_start")
            and value.get("signal_end")
        )
        value["schema_version"] = PIPELINE_SCHEMA_VERSION
        value["run_hash"] = canonical_hash(value)
        return value


@dataclass(frozen=True)
class ValidationSnapshot:
    run_id: str
    candidate_id: str
    candidate_version: str
    execution_profile_id: str
    metrics: dict[str, Any]
    gates: dict[str, dict[str, Any]]
    validation_status: str
    shadow_observation_allowed: bool
    live_eligibility: str = "LIVE_INELIGIBLE"
    scope: str = "full"
    scenario: str = "base"
    engine: str = "canonical"
    source_artifact_hashes: tuple[str, ...] = ()
    generated_at: str = field(default_factory=utc_now)

    @property
    def pipeline_status(self) -> str:
        if self.validation_status in {"FAILED", "FAIL", "BLOCKED"}:
            return "VALIDATION_FAILED"
        if self.validation_status == "RESEARCH_MORE":
            return "RESEARCH_MORE"
        return "RESEARCH_PRODUCED"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["schema_version"] = PIPELINE_SCHEMA_VERSION
        value["source_artifact_hashes"] = list(self.source_artifact_hashes)
        value["pipeline_status"] = self.pipeline_status
        value["snapshot_hash"] = canonical_hash(value)
        return value


@dataclass(frozen=True)
class ShadowBundle:
    bundle_id: str
    run_id: str
    candidate_id: str
    candidate_version: str
    blueprint_hash: str
    artifact_manifest_hash: str
    execution_profile: dict[str, Any]
    symbols: tuple[str, ...]
    sleeve: str
    component: str | None
    side: str
    timeframe: str
    strategy_parameters: dict[str, Any]
    required_context: tuple[str, ...]
    risk_cap: dict[str, Any]
    validation_status: str
    validation_caveats: tuple[str, ...]
    parity_scenario_id: str
    research_scenario_id: str = "base"
    live_execution_enabled: bool = False
    live_eligibility: str = "LIVE_INELIGIBLE"
    research_scope: str = "full"
    research_engine: str = "canonical"
    research_as_of: str | None = None
    status: str = "SHADOW_OBSERVATION_ALLOWED"
    expires_at: str | None = None
    validation_snapshot_hash: str | None = None
    generated_at: str = field(default_factory=utc_now)

    def validate(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if self.live_execution_enabled:
            errors.append("live_execution_must_be_false")
        if self.live_eligibility != "LIVE_INELIGIBLE":
            errors.append("live_eligibility_must_be_blocked")
        if not self.bundle_id or not self.run_id:
            errors.append("bundle_or_run_id_missing")
        if not self.execution_profile.get("profile_id"):
            errors.append("execution_profile_missing")
        if not self.symbols:
            errors.append("symbols_missing")
        if not self.sleeve:
            errors.append("sleeve_missing")
        if self.side not in {"LONG", "SHORT", "MIXED"}:
            errors.append("side_invalid")
        if self.side == "MIXED":
            from research.execution.rule_release import validate_portfolio_binding
            try:
                if self.execution_profile.get("schema_version") != "registered_rule_execution_profile_v2":
                    raise ValueError("mixed portfolio requires v2 financial profile")
                validate_portfolio_binding(self.strategy_parameters.get("rule_portfolio"),
                    [s.upper().removesuffix("USDT") for s in self.symbols])
                if self.strategy_parameters.get("execution_contract",{}).get("side") != "MIXED":
                    raise ValueError("mixed direction differs from registered execution")
            except (ValueError,TypeError,KeyError,AttributeError) as exc:
                errors.append("mixed_portfolio_invalid:"+str(exc))
        policy_check = strategy_policy_completeness(self.strategy_parameters)
        diagnostic = self.execution_profile.get("schema_version") == "registered_native_diagnostic_profile_v1"
        if diagnostic and (self.status != "SHADOW_PAUSED"
                or "full_strategy_risk_policy_missing" not in self.validation_caveats
                or not validate_native_diagnostic_profile(self.execution_profile, self.strategy_parameters)):
            errors.append("native_diagnostic_bundle_must_be_valid_and_paused")
        if not diagnostic and not policy_check["complete"]:
            errors.extend(f"strategy_policy_{field}" for field in policy_check["missing_fields"])
        if self.status not in {"SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING", "SHADOW_PAUSED", "SHADOW_EXPIRED"}:
            errors.append("shadow_status_invalid")
        return not errors, errors

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["symbols"] = list(self.symbols)
        value["required_context"] = list(self.required_context)
        value["validation_caveats"] = list(self.validation_caveats)
        value["schema_version"] = PIPELINE_SCHEMA_VERSION
        value["bundle_hash"] = canonical_hash(value)
        return value


# These contracts are deliberately separate from PIPELINE_SCHEMA_VERSION.
# Existing ResearchRun, ValidationSnapshot and ShadowBundle v1 payloads retain
# their historical serialization while new evidence gets explicit schemas.
STRATEGY_IDENTITY_SCHEMA_VERSION = "tradebotu_strategy_identity_v2"
LEGACY_STRATEGY_IDENTITY_SCHEMA_VERSION = "tradebotu_strategy_identity_v1"
STRATEGY_DEFINITION_INPUT_KINDS = frozenset({"long_signal_source", "long_exit_gates", "short_signal_source", "strategy_program"})
DECISION_RECORD_SCHEMA_VERSION = "tradebotu_decision_record_v1"
TRIAL_RECEIPT_SCHEMA_VERSION = "tradebotu_trial_receipt_v1"

EXECUTABLE_SOURCE_ROLES = (
    "signal",
    "entry",
    "suppression",
    "exit",
    "sizing",
    "risk",
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def _contract_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name}_must_be_non_empty_text")
    if value != value.strip():
        raise ValueError(f"{field_name}_must_not_have_outer_whitespace")
    return value


def _contract_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field_name}_must_be_lowercase_sha256")
    return value


def _contract_timestamp(value: Any, field_name: str) -> str:
    """Return an ISO-8601 timestamp normalized to UTC; reject naive clocks."""

    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name}_must_be_utc_aware_timestamp_text")
    parse_value = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        parsed = datetime.fromisoformat(parse_value)
    except ValueError as exc:
        raise ValueError(f"{field_name}_must_be_utc_aware_timestamp_text") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name}_must_be_utc_aware_timestamp_text")
    return parsed.astimezone(timezone.utc).isoformat()


def _contract_payload_fields(payload: Any, expected: set[str], contract_name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{contract_name}_payload_must_be_a_mapping")
    if any(not isinstance(key, str) for key in payload):
        raise ValueError(f"{contract_name}_payload_keys_must_be_text")
    actual = set(payload)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise ValueError(f"{contract_name}_payload_fields_invalid: {'; '.join(details)}")
    return payload


@dataclass(frozen=True)
class StrategyIdentity:
    """Content identity for one executable candidate version."""

    candidate_id: str
    candidate_version: str
    blueprint_hash: str
    execution_profile_hash: str
    parameter_hash: str
    executable_sources: Mapping[str, str]
    schema_version: str = STRATEGY_IDENTITY_SCHEMA_VERSION
    definition_inputs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _contract_text(self.candidate_id, "candidate_id")
        _contract_text(self.candidate_version, "candidate_version")
        _contract_sha256(self.blueprint_hash, "blueprint_hash")
        _contract_sha256(self.execution_profile_hash, "execution_profile_hash")
        _contract_sha256(self.parameter_hash, "parameter_hash")
        _contract_text(self.schema_version, "schema_version")
        if self.schema_version not in {STRATEGY_IDENTITY_SCHEMA_VERSION, LEGACY_STRATEGY_IDENTITY_SCHEMA_VERSION}:
            raise ValueError("strategy_identity_schema_version_unsupported")
        if not isinstance(self.executable_sources, Mapping):
            raise ValueError("executable_sources_must_be_role_to_hash_mapping")
        if any(not isinstance(role, str) for role in self.executable_sources):
            raise ValueError("executable_sources_roles_must_be_text")
        supplied_roles = set(self.executable_sources)
        required_roles = set(EXECUTABLE_SOURCE_ROLES)
        missing = sorted(required_roles - supplied_roles)
        extra = sorted(supplied_roles - required_roles)
        if missing or extra:
            raise ValueError(
                f"executable_sources_roles_invalid: missing={missing}; extra={extra}"
            )
        frozen_sources = {
            role: _contract_sha256(self.executable_sources[role], f"executable_sources.{role}")
            for role in EXECUTABLE_SOURCE_ROLES
        }
        object.__setattr__(self, "executable_sources", MappingProxyType(frozen_sources))
        if not isinstance(self.definition_inputs, Mapping):
            raise ValueError("definition_inputs_must_be_kind_to_hash_mapping")
        if any(kind not in STRATEGY_DEFINITION_INPUT_KINDS for kind in self.definition_inputs):
            raise ValueError("definition_inputs_kind_unsupported")
        if self.schema_version == LEGACY_STRATEGY_IDENTITY_SCHEMA_VERSION and self.definition_inputs:
            raise ValueError("legacy_strategy_identity_cannot_bind_definition_inputs")
        object.__setattr__(self, "definition_inputs", MappingProxyType({
            kind: _contract_sha256(value, f"definition_inputs.{kind}")
            for kind, value in sorted(self.definition_inputs.items())
        }))

    def _hash_payload(self) -> dict[str, Any]:
        value = {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "candidate_version": self.candidate_version,
            "blueprint_hash": self.blueprint_hash,
            "execution_profile_hash": self.execution_profile_hash,
            "parameter_hash": self.parameter_hash,
            "executable_sources": {
                role: self.executable_sources[role] for role in EXECUTABLE_SOURCE_ROLES
            },
        }
        if self.schema_version == STRATEGY_IDENTITY_SCHEMA_VERSION:
            value["definition_inputs"] = dict(self.definition_inputs)
        return value

    @property
    def identity_hash(self) -> str:
        return canonical_hash(self._hash_payload())

    def to_dict(self) -> dict[str, Any]:
        value = self._hash_payload()
        value["identity_hash"] = canonical_hash(value)
        return value

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StrategyIdentity":
        expected = {
            "schema_version",
            "candidate_id",
            "candidate_version",
            "blueprint_hash",
            "execution_profile_hash",
            "parameter_hash",
            "executable_sources",
            "identity_hash",
        }
        if isinstance(payload, Mapping) and payload.get("schema_version") == STRATEGY_IDENTITY_SCHEMA_VERSION:
            expected.add("definition_inputs")
        value = _contract_payload_fields(payload, expected, "strategy_identity")
        identity = cls(
            candidate_id=value["candidate_id"],
            candidate_version=value["candidate_version"],
            blueprint_hash=value["blueprint_hash"],
            execution_profile_hash=value["execution_profile_hash"],
            parameter_hash=value["parameter_hash"],
            executable_sources=value["executable_sources"],
            schema_version=value["schema_version"],
            definition_inputs=value.get("definition_inputs", {}),
        )
        if _contract_sha256(value["identity_hash"], "identity_hash") != identity.identity_hash:
            raise ValueError("strategy_identity_hash_mismatch")
        return identity


def strategy_definition_inputs(references: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Collect consumed rule artifacts, not time-varying market snapshots."""
    definitions = {}
    for reference in references:
        if not isinstance(reference, Mapping):
            raise ValueError("strategy_definition_reference_must_be_object")
        kind = reference.get("input_kind")
        if not isinstance(kind, str) or kind not in STRATEGY_DEFINITION_INPUT_KINDS:
            continue
        if kind in definitions:
            raise ValueError(f"duplicate_strategy_definition_input: {kind}")
        definitions[kind] = _contract_sha256(reference.get("sha256"), f"definition_inputs.{kind}")
    return dict(sorted(definitions.items()))


def validate_strategy_definition_binding(plan: Mapping[str, Any], *, allow_legacy: bool = False) -> None:
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    definitions = strategy_definition_inputs(plan.get("inputs", []))
    if identity.schema_version == LEGACY_STRATEGY_IDENTITY_SCHEMA_VERSION:
        if definitions and not allow_legacy:
            raise ValueError("CAPABILITY_REQUIRED: legacy strategy identity is read-only; bind definition inputs in v2")
        return
    if dict(identity.definition_inputs) != definitions:
        raise ValueError("strategy_identity_definition_inputs_mismatch")


@dataclass(frozen=True)
class DecisionRecord:
    """One candidate's decision for a symbol and candle."""

    candidate_id: str
    symbol: str
    timeframe: str
    decision: str
    reason: str
    bar_open: str
    bar_close: str
    decision_at: str
    strategy_identity_hash: str
    available_at: str | None = None
    schema_version: str = DECISION_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _contract_text(self.candidate_id, "candidate_id")
        _contract_text(self.symbol, "symbol")
        _contract_text(self.timeframe, "timeframe")
        _contract_text(self.decision, "decision")
        _contract_text(self.reason, "reason")
        if self.decision not in {"SIGNAL", "NO_SIGNAL", "BLOCKED"}:
            raise ValueError("decision_must_be_SIGNAL_NO_SIGNAL_or_BLOCKED")
        _contract_text(self.schema_version, "schema_version")
        if self.schema_version != DECISION_RECORD_SCHEMA_VERSION:
            raise ValueError("decision_record_schema_version_unsupported")
        _contract_sha256(self.strategy_identity_hash, "strategy_identity_hash")

        bar_open = _contract_timestamp(self.bar_open, "bar_open")
        bar_close = _contract_timestamp(self.bar_close, "bar_close")
        decision_at = _contract_timestamp(self.decision_at, "decision_at")
        available_at = (
            None
            if self.available_at is None
            else _contract_timestamp(self.available_at, "available_at")
        )
        open_dt = datetime.fromisoformat(bar_open)
        close_dt = datetime.fromisoformat(bar_close)
        decision_dt = datetime.fromisoformat(decision_at)
        if close_dt <= open_dt:
            raise ValueError("bar_close_must_follow_bar_open")
        if decision_dt < open_dt:
            raise ValueError("decision_at_must_not_precede_bar_open")
        if available_at is not None and decision_dt < datetime.fromisoformat(available_at):
            raise ValueError("decision_at_must_not_precede_available_at")

        object.__setattr__(self, "bar_open", bar_open)
        object.__setattr__(self, "bar_close", bar_close)
        object.__setattr__(self, "decision_at", decision_at)
        object.__setattr__(self, "available_at", available_at)

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "decision": self.decision,
            "reason": self.reason,
            "bar_open": self.bar_open,
            "bar_close": self.bar_close,
            "available_at": self.available_at,
            "decision_at": self.decision_at,
            "strategy_identity_hash": self.strategy_identity_hash,
        }

    @property
    def decision_hash(self) -> str:
        return canonical_hash(self._hash_payload())

    def to_dict(self) -> dict[str, Any]:
        value = self._hash_payload()
        value["decision_hash"] = canonical_hash(value)
        return value

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DecisionRecord":
        expected = {
            "schema_version",
            "candidate_id",
            "symbol",
            "timeframe",
            "decision",
            "reason",
            "bar_open",
            "bar_close",
            "available_at",
            "decision_at",
            "strategy_identity_hash",
            "decision_hash",
        }
        value = _contract_payload_fields(payload, expected, "decision_record")
        record = cls(
            candidate_id=value["candidate_id"],
            symbol=value["symbol"],
            timeframe=value["timeframe"],
            decision=value["decision"],
            reason=value["reason"],
            bar_open=value["bar_open"],
            bar_close=value["bar_close"],
            available_at=value["available_at"],
            decision_at=value["decision_at"],
            strategy_identity_hash=value["strategy_identity_hash"],
            schema_version=value["schema_version"],
        )
        if _contract_sha256(value["decision_hash"], "decision_hash") != record.decision_hash:
            raise ValueError("decision_record_hash_mismatch")
        return record


@dataclass(frozen=True)
class TrialReceipt:
    """Immutable declaration of a registered trial before its execution."""

    experiment_id: str
    registration_hash: str
    trial_id: str
    ordinal: int
    strategy_identity_hash: str
    parameter_hash: str
    candidate_family: str
    evaluated_periods: tuple[str, ...]
    claimed_at: str
    schema_version: str = TRIAL_RECEIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _contract_text(self.experiment_id, "experiment_id")
        _contract_sha256(self.registration_hash, "registration_hash")
        _contract_text(self.trial_id, "trial_id")
        if type(self.ordinal) is not int or self.ordinal < 1:
            raise ValueError("ordinal_must_be_positive_integer")
        _contract_sha256(self.strategy_identity_hash, "strategy_identity_hash")
        _contract_sha256(self.parameter_hash, "parameter_hash")
        _contract_text(self.candidate_family, "candidate_family")
        _contract_text(self.schema_version, "schema_version")
        if self.schema_version != TRIAL_RECEIPT_SCHEMA_VERSION:
            raise ValueError("trial_receipt_schema_version_unsupported")

        if isinstance(self.evaluated_periods, (str, bytes)) or not isinstance(
            self.evaluated_periods, Sequence
        ):
            raise ValueError("evaluated_periods_must_be_a_sequence_of_labels")
        periods = tuple(
            _contract_text(period, "evaluated_period") for period in self.evaluated_periods
        )
        if not periods:
            raise ValueError("evaluated_periods_must_not_be_empty")
        if len(set(periods)) != len(periods):
            raise ValueError("evaluated_periods_must_be_unique")
        object.__setattr__(self, "evaluated_periods", periods)
        object.__setattr__(self, "claimed_at", _contract_timestamp(self.claimed_at, "claimed_at"))

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "registration_hash": self.registration_hash,
            "trial_id": self.trial_id,
            "ordinal": self.ordinal,
            "strategy_identity_hash": self.strategy_identity_hash,
            "parameter_hash": self.parameter_hash,
            "candidate_family": self.candidate_family,
            "evaluated_periods": list(self.evaluated_periods),
            "claimed_at": self.claimed_at,
        }

    @property
    def receipt_hash(self) -> str:
        return canonical_hash(self._hash_payload())

    def to_dict(self) -> dict[str, Any]:
        value = self._hash_payload()
        value["receipt_hash"] = canonical_hash(value)
        return value

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TrialReceipt":
        expected = {
            "schema_version",
            "experiment_id",
            "registration_hash",
            "trial_id",
            "ordinal",
            "strategy_identity_hash",
            "parameter_hash",
            "candidate_family",
            "evaluated_periods",
            "claimed_at",
            "receipt_hash",
        }
        value = _contract_payload_fields(payload, expected, "trial_receipt")
        receipt = cls(
            experiment_id=value["experiment_id"],
            registration_hash=value["registration_hash"],
            trial_id=value["trial_id"],
            ordinal=value["ordinal"],
            strategy_identity_hash=value["strategy_identity_hash"],
            parameter_hash=value["parameter_hash"],
            candidate_family=value["candidate_family"],
            evaluated_periods=value["evaluated_periods"],
            claimed_at=value["claimed_at"],
            schema_version=value["schema_version"],
        )
        if _contract_sha256(value["receipt_hash"], "receipt_hash") != receipt.receipt_hash:
            raise ValueError("trial_receipt_hash_mismatch")
        return receipt


def new_run_id(prefix: str = "research") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:10]}"


def environment_fingerprint(root: str | Path) -> dict[str, Any]:
    root_path = Path(root).resolve()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_revision": _safe_git_revision(root_path),
        "root": str(root_path),
    }


def write_json_atomic(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    backup = target.with_suffix(target.suffix + ".bak")
    if target.exists():
        backup_tmp = backup.with_suffix(backup.suffix + ".tmp")
        shutil.copyfile(target, backup_tmp)
        with backup_tmp.open("r+b") as handle:
            os.fsync(handle.fileno())
        backup_tmp.replace(backup)
    temporary.replace(target)
    # A directory fsync is not available on every Windows filesystem; the
    # file fsync above is the portable durability boundary for this local app.


def load_json_object(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload
