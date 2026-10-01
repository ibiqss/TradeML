"""Identity-bound execution bridge for registered rolling-raw H96 SHORTs.

Signal preparation belongs to the separate registered SHORT worker. This
module accepts its prepared frames, runs only the shared Backtrader lifecycle,
and binds every prepared candle (including rejected opportunities) to the
registered strategy identity. It is diagnostic evidence and never returns
acceptance.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Protocol

import numpy as np
import pandas as pd

from analysis.pipeline_contracts import StrategyIdentity
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from analysis.strategy_factory.decision_trace import (
    AVAILABILITY_BASIS,
    BoundDecisionTrace,
    _observed_availability_for_trace,
    bind_decision_trace,
    deserialize_decision_trace,
)
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from analysis.strategy_factory.registered_trial_inputs import RegisteredTrialInputs
from analysis.strategy_factory.registered_short_signal_generator import MODEL_SEED


SHORT_REGISTERED_EXECUTION_VERSION = "short_h96_rolling_raw_v1"
SHORT_REGISTERED_REGIMES = {
    IDS[1]: "SIDEWAYS_LOWVOL",
    IDS[2]: "TRANSITION",
}
SHORT_ENGINE_CONFIG = {
    "side": "SHORT",
    "delay": 0,
    "horizon": 96,
    "exit_mode": "next_open",
    "cost_bps": 20.0,
}
SHORT_EXECUTION_CONTRACT = {
    "side": "SHORT",
    "delay": 0,
    "horizon": 96,
    "exit_mode": "next_open",
    "round_trip_cost_bps": 20.0,
    "stop": None,
    "take_profit": None,
    "sizing_policy": "fixed_unit_diagnostic_only",
    "risk_policy": "diagnostic_only",
    "funding_model": "excluded_raw_diagnostic",
}
SHORT_CANDIDATE_SEMANTICS = {
    "side": "SHORT",
    "entry": "next_open",
    "entry_fill": "open[t+1]",
    "exit": "next_open_after_h96",
    "exit_fill": "open[t+97]",
    "horizon_bars": 96,
    "stop": "none",
    "signal_model": "rolling_raw_refit",
}
_QUANTILE_SOURCE_PATH = (
    "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json"
)
_QUANTILE_SOURCE_KIND = "short_signal_source"
_RAW_CONTROL_FRAMES_SERIALIZER_PATH = "analysis/strategy_factory/registered_control_frames.py"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_IDENTITY_SOURCE_PATHS = {
    "signal": "analysis/strategy_factory/registered_short_signal_generator.py",
    "entry": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "suppression": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "exit": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "sizing": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "risk": "analysis/strategy_factory/backtrader_reference_strategy.py",
}
_REQUIRED_RUNTIME_SOURCE_PATHS = frozenset(
    {
        "analysis/__init__.py",
        "analysis/strategy_factory/__init__.py",
        "data/__init__.py",
        "data/candle_clock.py",
        "data/historical_loader.py",
        "data/historical_schema.py",
        "data/historical_snapshot_store.py",
        "analysis/pipeline_contracts.py",
        "analysis/strategy_factory/alpha_allocator.py",
        "analysis/strategy_factory/alpha_contracts.py",
        "analysis/strategy_factory/alpha_families.py",
        "analysis/strategy_factory/blueprint.py",
        "analysis/strategy_factory/context_contracts.py",
        "analysis/strategy_factory/contextual_regime_research.py",
        "analysis/strategy_factory/cross_asset_sniper_validation.py",
        "analysis/strategy_factory/discovery/proposal_builder.py",
        "analysis/strategy_factory/discovery_contracts.py",
        "analysis/strategy_factory/discovery_controller.py",
        "analysis/strategy_factory/event_study_core.py",
        "analysis/strategy_factory/forced_flow_edge_discovery.py",
        "analysis/strategy_factory/ledger_reconciliation.py",
        "analysis/strategy_factory/long_50k_combo_extension_mix_search.py",
        "analysis/strategy_factory/long_50k_combo_extension_probe.py",
        "analysis/strategy_factory/long_50k_combo_extension_validation.py",
        "analysis/strategy_factory/long_50k_composed_candidate_validation.py",
        "analysis/strategy_factory/long_50k_continuation_grid.py",
        "analysis/strategy_factory/long_50k_dynamic_horizon_search.py",
        "analysis/strategy_factory/long_50k_extension_guard_grid.py",
        "analysis/strategy_factory/long_50k_gate_extension_full_composition.py",
        "analysis/strategy_factory/long_50k_loss_gate_combo_search.py",
        "analysis/strategy_factory/long_50k_loss_separator_deep_search.py",
        "analysis/strategy_factory/long_50k_multiscope_extension_search.py",
        "analysis/strategy_factory/long_50k_trade_autopsy.py",
        "analysis/strategy_factory/long_alpha_mechanism_grid_research.py",
        "analysis/strategy_factory/long_broad_temporal_search.py",
        "analysis/strategy_factory/long_per_symbol_temporal_search.py",
        "analysis/strategy_factory/long_temporal_context_research.py",
        "analysis/strategy_factory/mechanism.py",
        "analysis/strategy_factory/recent_regime_edge_search.py",
        "analysis/strategy_factory/regime_contract.py",
        "analysis/strategy_factory/regime_mechanism_search.py",
        "analysis/strategy_factory/research_contracts.py",
        "analysis/strategy_factory/research_experiment.py",
        "analysis/strategy_factory/research_governance.py",
        "analysis/strategy_factory/research_window.py",
        "analysis/strategy_factory/risk_contract.py",
        "analysis/strategy_factory/short_70k_active_mechanism_expansion.py",
        "analysis/strategy_factory/short_70k_causal_ranker.py",
        "analysis/strategy_factory/short_regime_scope.py",
        "analysis/strategy_factory/three_reference_forward_evidence.py",
        "analysis/strategy_factory/three_reference_source_lineage.py",
        "analysis/strategy_factory/registered_long_execution.py",
        "analysis/strategy_factory/registered_trial_runner.py",
        "analysis/strategy_factory/trial_receipts.py",
        "analysis/strategy_factory/registered_trial_inputs.py",
        "analysis/strategy_factory/registered_short_execution.py",
        "analysis/strategy_factory/registered_short_input_adapter.py",
        "analysis/strategy_factory/registered_long_input_adapter.py",
        "analysis/strategy_factory/registered_short_signal_generator.py",
        "analysis/strategy_factory/three_reference_strategy_backtrader.py",
        "analysis/strategy_factory/backtrader_reference_strategy.py",
        "analysis/strategy_factory/decision_trace.py",
    }
)


class RegisteredShortInputsProtocol(Protocol):
    """Small structural contract consumed from the separate SHORT worker."""

    engine_frames: Mapping[str, pd.DataFrame]
    input_hashes: Mapping[str, str]
    point_in_time_status: str
    context_point_in_time: Mapping[str, str]
    observed_available_at: Mapping[str, pd.Series]
    peer_basket_returns_24: Mapping[str, pd.Series]
    relative_strength_24: Mapping[str, pd.Series]
    candidate_id: str
    candidate_version: str
    regime_id: str
    quantiles: Mapping[str, float]
    embargo_bars: int
    rolling_evidence: tuple[Mapping[str, Any], ...]
    engine_config: Mapping[str, Any]
    registration_evidence: Mapping[str, Any]


@dataclass(frozen=True)
class RegisteredShortExecution:
    """Raw SHORT execution artifacts with an explicit non-acceptance status."""

    prepared_inputs: RegisteredShortInputsProtocol
    engine_result: Mapping[str, Any]
    decision_trace: BoundDecisionTrace
    ledger_rows: tuple[Mapping[str, Any], ...]
    status: str
    reason: str
    cost_model: Mapping[str, Any]
    sizing_diagnostics: Mapping[str, Any]
    risk_diagnostics: Mapping[str, Any]
    engine_frames_snapshot_base64: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "status": self.status,
            "reason": self.reason,
            "decision_trace": self.decision_trace.to_dict(),
            "engine_result": dict(self.engine_result),
            "ledger_rows": list(self.ledger_rows),
            "point_in_time_status": self.prepared_inputs.point_in_time_status,
            "context_point_in_time": dict(self.prepared_inputs.context_point_in_time),
            "cost_model": dict(self.cost_model),
            "sizing_diagnostics": dict(self.sizing_diagnostics),
            "risk_diagnostics": dict(self.risk_diagnostics),
            "registration_evidence": dict(self.prepared_inputs.registration_evidence),
            "rolling_evidence": [dict(item) for item in self.prepared_inputs.rolling_evidence],
            "execution_contract": dict(SHORT_EXECUTION_CONTRACT),
        }
        if self.engine_frames_snapshot_base64 is not None:
            payload["engine_frames_snapshot_base64"] = self.engine_frames_snapshot_base64
        return payload


def _raw_control_frames_serializer(
    plan: Mapping[str, Any],
    *,
    inputs: RegisteredTrialInputs | None = None,
    root: str | Path | None = None,
):
    """Load the exact frame codec pinned by an optional raw-control contract."""
    replay = plan.get("raw_control_replay")
    if not isinstance(replay, Mapping):
        raise ValueError("registered SHORT raw-control replay contract is malformed")
    pin = replay.get("frames_serializer_artifact")
    if (
        not isinstance(pin, Mapping)
        or set(pin) != {"path", "sha256"}
        or pin.get("path") != _RAW_CONTROL_FRAMES_SERIALIZER_PATH
        or not isinstance(pin.get("sha256"), str)
        or len(pin["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in pin["sha256"])
    ):
        raise ValueError("registered SHORT raw-control frame serializer pin is missing or malformed")
    refs = plan.get("inputs")
    if not isinstance(refs, list):
        raise ValueError("registered SHORT raw-control frame serializer input is missing")
    path_refs = [
        item for item in refs
        if isinstance(item, Mapping)
        and item.get("role") == "code"
        and item.get("path") == _RAW_CONTROL_FRAMES_SERIALIZER_PATH
    ]
    if len(path_refs) != 1 or path_refs[0].get("sha256") != pin["sha256"]:
        raise ValueError("registered SHORT raw-control frame serializer pin is not uniquely registered")

    if inputs is not None:
        source_bytes = inputs.require(path_refs[0]).verified_bytes
    else:
        if root is None:
            raise ValueError("registered SHORT raw-control serializer verification requires its input root")
        from analysis.strategy_factory import research_governance as gov

        _, source_bytes = gov._read_verified_bytes(
            Path(root), dict(pin), "registered SHORT raw-control frame serializer"
        )
    if hashlib.sha256(source_bytes).hexdigest() != pin["sha256"]:
        raise ValueError("registered SHORT raw-control frame serializer bytes differ from the plan pin")

    module = importlib.import_module("analysis.strategy_factory.registered_control_frames")
    expected_path = (_REPOSITORY_ROOT / _RAW_CONTROL_FRAMES_SERIALIZER_PATH).resolve(strict=True)
    try:
        loaded_path = Path(module.__file__).resolve(strict=True)
        loaded_bytes = loaded_path.read_bytes()
    except (AttributeError, OSError) as exc:
        raise ValueError("registered SHORT raw-control serializer was not loaded from staged code") from exc
    if loaded_path != expected_path or loaded_bytes != source_bytes:
        raise ValueError("registered SHORT raw-control serializer is not the staged pinned code input")
    return module


def _serialize_raw_control_frames(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    frames: Mapping[str, Any],
    expected_engine_input_hash: str,
    *,
    codec: Any = None,
) -> str | None:
    if "raw_control_replay" not in plan:
        return None
    if codec is None:
        codec = _raw_control_frames_serializer(plan, inputs=inputs)
    serialized = codec.serialize_engine_frames(frames)
    roundtrip = codec.deserialize_engine_frames(serialized)
    if codec.hash_engine_inputs(roundtrip) != expected_engine_input_hash:
        raise ValueError("registered SHORT raw-control frame roundtrip hash differs from decision trace")
    return base64.b64encode(serialized).decode("ascii")


def _validate_raw_control_snapshot(
    root: str | Path,
    plan: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    execution: Mapping[str, Any],
    trace: BoundDecisionTrace,
) -> None:
    reference = artifacts.get("engine_frames_snapshot")
    if (
        not isinstance(reference, Mapping)
        or set(reference) != {"path", "sha256"}
        or execution.get("engine_frames_snapshot_artifact") != reference
    ):
        raise ValueError("registered SHORT execution does not bind its exact engine frame snapshot artifact")
    codec = _raw_control_frames_serializer(plan, root=root)
    from analysis.strategy_factory import research_governance as gov

    _, snapshot_bytes = gov._read_verified_bytes(
        Path(root), dict(reference), "registered SHORT engine frame snapshot"
    )
    frames = codec.deserialize_engine_frames(snapshot_bytes)
    if codec.hash_engine_inputs(frames) != execution.get("engine_input_hash"):
        raise ValueError("registered SHORT engine frame snapshot hash differs from execution")
    trace_mask = {
        (row.record.symbol, row.record.bar_open): row.setup
        for row in trace.rows
    }
    frame_mask = {
        (symbol, stamp.isoformat()): bool(value)
        for symbol, frame in frames.items()
        for stamp, value in zip(frame.index, frame["setup"], strict=True)
    }
    if frame_mask != trace_mask:
        raise ValueError("registered SHORT engine frame setup mask disagrees with decision trace")


def _validate_diagnostic_train_observations(result: Mapping[str, Any]) -> None:
    """Allow a separately governance-verified train-only score without acceptance."""
    score = result.get("train_score")
    reference = result.get("train_observations_artifact")
    if score is None and reference is None:
        return
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
        or not isinstance(reference, Mapping)
        or set(reference) != {"path", "sha256"}
        or not isinstance(reference.get("path"), str)
        or not reference["path"]
        or not isinstance(reference.get("sha256"), str)
        or len(reference["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in reference["sha256"])
        or result.get("score_window") != "train_only"
    ):
        raise ValueError("registered SHORT diagnostic score requires a bound train-only observation artifact")


def _candidate_identity(plan: Mapping[str, Any]) -> tuple[str, str]:
    candidate_id = plan.get("candidate_id")
    candidate_version = plan.get("candidate_version")
    if candidate_version != SHORT_REGISTERED_EXECUTION_VERSION:
        raise ValueError("registered SHORT execution version is not supported")
    if candidate_id not in SHORT_REGISTERED_REGIMES:
        raise ValueError("registered SHORT candidate ID is not one of the two current SHORT IDs")
    scope = plan.get("scope")
    regime = SHORT_REGISTERED_REGIMES[candidate_id]
    if (
        not isinstance(scope, Mapping)
        or scope.get("timeframe") != "1h"
        or scope.get("symbols") != list(SYMBOLS)
        or scope.get("regimes") != [regime]
    ):
        raise ValueError("registered SHORT scope does not match the candidate identity")
    return candidate_id, regime


def _execution_contract(
    plan: Mapping[str, Any], trial_spec: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    parameters = trial_spec.get("parameters")
    if not isinstance(parameters, Mapping) or set(parameters) != {"execution_contract"}:
        raise ValueError("registered SHORT trial requires only its static execution_contract")
    contract = parameters.get("execution_contract")
    if not isinstance(contract, Mapping) or dict(contract) != SHORT_EXECUTION_CONTRACT:
        raise ValueError("registered SHORT execution contract differs from the static H96 contract")
    if plan.get("execution_contract") is not None and plan.get("execution_contract") != SHORT_EXECUTION_CONTRACT:
        raise ValueError("registered SHORT plan execution contract differs from the static H96 contract")
    engine_config = {
        **SHORT_ENGINE_CONFIG,
        "extensions": None,
        "loss_pause": False,
        "legacy_reservations": False,
        "notional": 1000.0,
    }
    return dict(contract), engine_config


def _verify_trial_claim(
    plan: Mapping[str, Any], trial_spec: Mapping[str, Any], receipt: Mapping[str, Any]
) -> StrategyIdentity:
    if not isinstance(receipt, Mapping):
        raise ValueError("registered SHORT durable receipt is required")
    trial_id = trial_spec.get("trial_id")
    seed = trial_spec.get("seed")
    parameters = trial_spec.get("parameters")
    if (
        not isinstance(trial_id, str)
        or receipt.get("trial_id") != trial_id
        or isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed != MODEL_SEED
        or plan.get("seed") != MODEL_SEED
        or not isinstance(parameters, Mapping)
    ):
        raise ValueError("registered SHORT plan/trial seed must equal the fixed raw-model seed")

    from analysis.strategy_factory import research_governance as gov

    expected_parameter_hash = gov.digest({"parameters": parameters, "seed": seed})
    if (
        trial_spec.get("trial_config_hash") != expected_parameter_hash
        or receipt.get("parameter_hash") != expected_parameter_hash
    ):
        raise ValueError("registered SHORT receipt is not bound to its preregistered trial configuration")
    all_specs = gov._trial_specs_by_id(dict(plan))
    if all_specs is None or all_specs.get(trial_id) != dict(trial_spec):
        raise ValueError("registered SHORT trial spec is not in the immutable plan roster")

    identity_payload = plan.get("strategy_identity")
    if not isinstance(identity_payload, Mapping):
        raise ValueError("registered SHORT strategy identity is missing")
    identity = StrategyIdentity.from_dict(identity_payload)
    if (
        identity.candidate_id != plan.get("candidate_id")
        or identity.candidate_version != plan.get("candidate_version")
        or receipt.get("strategy_identity_hash") != identity.identity_hash
    ):
        raise ValueError("registered SHORT strategy identity does not match candidate or receipt")
    return identity


def _verify_executable_source_bindings(
    plan: Mapping[str, Any], inputs: RegisteredTrialInputs
) -> None:
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    source_artifacts = plan.get("executable_source_artifacts")
    refs = plan.get("inputs")
    if not isinstance(source_artifacts, Mapping) or not isinstance(refs, list):
        raise ValueError("registered SHORT executable source artifacts and inputs are required")
    if set(source_artifacts) != set(identity.executable_sources):
        raise ValueError("registered SHORT source roles differ from StrategyIdentity")

    code_refs: dict[str, list[Mapping[str, Any]]] = {}
    for reference in refs:
        if isinstance(reference, Mapping) and reference.get("role") == "code":
            code_refs.setdefault(str(reference.get("path", "")), []).append(reference)

    expected_hashes: dict[str, str] = {}
    for role, expected_path in _IDENTITY_SOURCE_PATHS.items():
        source_ref = source_artifacts.get(role)
        if not isinstance(source_ref, Mapping) or set(source_ref) != {"path", "sha256"}:
            raise ValueError(f"registered SHORT source reference is malformed: {role}")
        expected_hash = identity.executable_sources[role]
        if source_ref.get("path") != expected_path or source_ref.get("sha256") != expected_hash:
            raise ValueError(f"registered SHORT {role} source differs from StrategyIdentity")
        expected_hashes[expected_path] = expected_hash

    for relative in _REQUIRED_RUNTIME_SOURCE_PATHS:
        source_path = (_REPOSITORY_ROOT / Path(relative)).resolve(strict=True)
        try:
            source_path.relative_to(_REPOSITORY_ROOT)
        except ValueError as exc:
            raise ValueError("registered SHORT runtime source escaped the repository root") from exc
        current_bytes = source_path.read_bytes()
        current_hash = hashlib.sha256(current_bytes).hexdigest()
        expected_hash = expected_hashes.get(relative, current_hash)
        matches = code_refs.get(relative, [])
        if len(matches) != 1 or matches[0].get("sha256") != expected_hash:
            raise ValueError(f"registered SHORT runtime source is not uniquely registered: {relative}")
        captured = inputs.require(matches[0]).verified_bytes
        if hashlib.sha256(captured).hexdigest() != expected_hash or captured != current_bytes:
            raise ValueError(f"registered SHORT runtime source drifted from its registered hash: {relative}")

    for relative, expected_hash in expected_hashes.items():
        current_bytes = (_REPOSITORY_ROOT / Path(relative)).read_bytes()
        if hashlib.sha256(current_bytes).hexdigest() != expected_hash:
            raise ValueError(f"registered SHORT StrategyIdentity source drifted: {relative}")


def _captured_source_quantiles(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    *,
    regime_id: str,
) -> tuple[dict[str, float], str]:
    refs = plan.get("inputs")
    if not isinstance(refs, list):
        raise ValueError("registered SHORT inputs are missing")
    matches = [
        ref for ref in refs
        if isinstance(ref, Mapping)
        and ref.get("role") != "code"
        and ref.get("input_kind") == _QUANTILE_SOURCE_KIND
    ]
    if len(matches) != 1 or matches[0].get("path") != _QUANTILE_SOURCE_PATH:
        raise ValueError("registered SHORT requires exactly one canonical captured H96 quantile source")
    entry = inputs.require(matches[0])
    if hashlib.sha256(entry.verified_bytes).hexdigest() != entry.sha256:
        raise ValueError("registered SHORT captured quantile source bytes fail their registered hash")
    try:
        payload = json.loads(entry.verified_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("registered SHORT captured H96 quantile source is malformed") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != "short_70k_causal_ranker_v1"
        or payload.get("report") != "SHORT_70K_CAUSAL_RANKER"
        or payload.get("side_scope") != "SHORT_ONLY"
        or payload.get("symbols") != list(SYMBOLS)
    ):
        raise ValueError("registered SHORT captured quantile source identity is not canonical")
    experiment_id = f"short_70k_causal_ranker_{regime_id}_96"
    validations = payload.get("canonical_validation")
    if not isinstance(validations, list):
        raise ValueError("registered SHORT captured source lacks canonical H96 validation")
    rows = [
        row for row in validations
        if isinstance(row, Mapping)
        and isinstance(row.get("spec"), Mapping)
        and row["spec"].get("experiment_id") == experiment_id
    ]
    if len(rows) != 1:
        raise ValueError("registered SHORT captured source must contain one H96 result for its regime")
    spec = rows[0]["spec"]
    profile = spec.get("execution_profile")
    exit_spec = spec.get("exit_spec")
    mechanism = rows[0].get("mechanism_research")
    if (
        spec.get("candidate_id") != "SHORT_70K_CAUSAL_RANKER"
        or spec.get("candidate_version") != "short_70k_causal_ranker_v1"
        or spec.get("side") != "SHORT"
        or spec.get("timeframe") != "1h"
        or spec.get("regime_id") != regime_id
        or spec.get("symbols") != list(SYMBOLS)
        or not isinstance(profile, Mapping)
        or profile.get("horizon_bars") != 96
        or profile.get("entry_latency_bars") != 0
        or not isinstance(exit_spec, Mapping)
        or exit_spec.get("horizon_bars") != 96
        or exit_spec.get("stop_atr_mult") is not None
        or exit_spec.get("target_rr") is not None
        or not isinstance(mechanism, Mapping)
        or mechanism.get("regime") != regime_id
        or mechanism.get("horizon_bars") != 96
    ):
        raise ValueError("registered SHORT captured source H96 execution identity mismatch")
    selected = mechanism.get("selected_by_symbol")
    if not isinstance(selected, Mapping) or set(selected) != set(SYMBOLS):
        raise ValueError("registered SHORT captured source must provide exact per-symbol quantiles")
    quantiles: dict[str, float] = {}
    for symbol in SYMBOLS:
        item = selected[symbol]
        raw = item.get("quantile") if isinstance(item, Mapping) else None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"registered SHORT {symbol} preregistered quantile is invalid")
        value = float(raw)
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise ValueError(f"registered SHORT {symbol} preregistered quantile is invalid")
        quantiles[symbol] = value
    return quantiles, entry.sha256


def _validate_prepared_inputs(
    plan: Mapping[str, Any],
    prepared: RegisteredShortInputsProtocol,
    inputs: RegisteredTrialInputs,
    *,
    candidate_id: str,
    regime_id: str,
) -> dict[str, pd.DataFrame]:
    required_fields = (
        "engine_frames", "input_hashes", "point_in_time_status", "context_point_in_time",
        "observed_available_at",
        "peer_basket_returns_24", "relative_strength_24", "candidate_id", "candidate_version",
        "regime_id", "quantiles", "embargo_bars", "rolling_evidence", "engine_config",
        "registration_evidence",
    )
    if any(not hasattr(prepared, field) for field in required_fields):
        raise TypeError("registered SHORT prepared input does not satisfy the worker protocol")
    if (
        prepared.candidate_id != candidate_id
        or prepared.candidate_version != SHORT_REGISTERED_EXECUTION_VERSION
        or prepared.regime_id != regime_id
    ):
        raise ValueError("registered SHORT prepared candidate/version/regime binding mismatch")
    if prepared.point_in_time_status != "NOT_VALIDATED":
        raise ValueError("registered SHORT point-in-time status must remain NOT_VALIDATED")
    if dict(prepared.engine_config) != SHORT_ENGINE_CONFIG:
        raise ValueError("registered SHORT prepared engine configuration differs from static H96 contract")

    plan_refs = plan.get("inputs")
    if not isinstance(plan_refs, list):
        raise ValueError("registered SHORT plan inputs are missing")
    for reference in plan_refs:
        entry = inputs.require(reference)
        if hashlib.sha256(entry.verified_bytes).hexdigest() != entry.sha256:
            raise ValueError("registered SHORT captured input bytes fail their registered hash")

    scope = plan["scope"]
    start = pd.Timestamp(scope.get("start"))
    end = pd.Timestamp(scope.get("end"))
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("registered SHORT scope boundaries must be timezone-aware")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if end <= start or start != start.floor("h") or end != end.floor("h"):
        raise ValueError("registered SHORT scope boundaries must be ordered UTC hours")
    expected_index = pd.date_range(start, end, freq="1h", inclusive="left")
    from analysis.strategy_factory.registered_short_input_adapter import (
        validate_registered_short_rolling_evidence,
    )

    validate_registered_short_rolling_evidence(
        prepared.rolling_evidence,
        expected_index=expected_index,
        regime_id=regime_id,
        embargo_bars=prepared.embargo_bars,
        quantiles=prepared.quantiles,
        final_inference_policy=plan.get("execution", {}).get("rolling_final_inference_policy", "require_complete"),
    )
    evidence = prepared.registration_evidence
    evidence_scope = evidence.get("scope") if isinstance(evidence, Mapping) else None
    if (
        not isinstance(evidence_scope, Mapping)
        or evidence_scope.get("timeframe") != "1h"
        or evidence_scope.get("start") != start.isoformat()
        or evidence_scope.get("end_exclusive") != end.isoformat()
        or evidence_scope.get("rows_per_symbol") != len(expected_index)
    ):
        raise ValueError("registered SHORT prepared scope differs from preregistered full scope")

    if not isinstance(prepared.engine_frames, Mapping) or set(prepared.engine_frames) != set(SYMBOLS):
        raise ValueError("registered SHORT prepared frames must cover exactly the registered symbols")
    frames: dict[str, pd.DataFrame] = {}
    expected_columns = (
        "open", "high", "low", "close", "volume", "setup",
        "context_available", "oi6", "shock",
    )
    for symbol in SYMBOLS:
        frame = prepared.engine_frames[symbol]
        if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != expected_columns:
            raise ValueError(f"registered SHORT {symbol} frame columns differ from the worker protocol")
        if not frame.index.equals(expected_index):
            raise ValueError(f"registered SHORT {symbol} frame does not cover the exact registered scope")
        if not pd.api.types.is_bool_dtype(frame["setup"].dtype) or frame["setup"].isna().any():
            raise ValueError(f"registered SHORT {symbol} setup mask must be complete boolean values")
        if (
            not pd.api.types.is_bool_dtype(frame["context_available"].dtype)
            or frame["context_available"].isna().any()
            or (frame["setup"].astype(bool) & ~frame["context_available"].astype(bool)).any()
        ):
            raise ValueError(
                f"registered SHORT {symbol} context availability must be a complete safe boolean mask"
            )
        frames[symbol] = frame.copy(deep=True)
        frames[symbol].attrs = {}

    first_inference = min(
        pd.Timestamp(item["inference_interval"]["start"])
        for item in prepared.rolling_evidence
    )
    for symbol in SYMBOLS:
        warmup_setup = frames[symbol].loc[
            frames[symbol].index < first_inference, "setup"
        ]
        if warmup_setup.astype(bool).any():
            raise ValueError(
                f"registered SHORT {symbol} prepared setup is true before first fitted inference fold"
            )

    source_quantiles, source_hash = _captured_source_quantiles(
        plan, inputs, regime_id=regime_id
    )
    if dict(prepared.quantiles) != source_quantiles:
        raise ValueError("registered SHORT prepared quantiles differ from captured preregistered source")
    source_evidence = evidence.get("quantile_source")
    if (
        not isinstance(source_evidence, Mapping)
        or source_evidence.get("path") != _QUANTILE_SOURCE_PATH
        or source_evidence.get("sha256") != source_hash
        or source_evidence.get("input_kind") != _QUANTILE_SOURCE_KIND
    ):
        raise ValueError("registered SHORT quantile source evidence is not bound to captured bytes")
    if evidence.get("candidate_id") != candidate_id or evidence.get("candidate_version") != SHORT_REGISTERED_EXECUTION_VERSION:
        raise ValueError("registered SHORT preparation evidence candidate binding mismatch")
    if evidence.get("regime_id") != regime_id or evidence.get("engine_config") != SHORT_ENGINE_CONFIG:
        raise ValueError("registered SHORT preparation evidence contract mismatch")
    if evidence.get("candidate_semantics") != SHORT_CANDIDATE_SEMANTICS:
        raise ValueError("registered SHORT candidate execution semantics mismatch")
    generator = evidence.get("generator_config")
    if (
        not isinstance(generator, Mapping)
        or generator.get("horizon_bars") != 96
        or generator.get("label_available_after_bars") != 97
        or generator.get("round_trip_cost_bps") != 20.0
        or generator.get("embargo_bars") != prepared.embargo_bars
        or generator.get("fit_policy") != "purged_rolling_refit"
        or generator.get("final_inference_policy", "require_complete")
        != plan.get("execution", {}).get("rolling_final_inference_policy", "require_complete")
    ):
        raise ValueError("registered SHORT rolling evidence does not match the H96 contract")

    registered_hashes = {
        entry.sha256 for entry in inputs.verified_inputs
    }
    if not isinstance(prepared.input_hashes, Mapping) or not prepared.input_hashes:
        raise ValueError("registered SHORT prepared inputs must include captured source hashes")
    for label, digest in prepared.input_hashes.items():
        if (
            not isinstance(label, str)
            or not label
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
            or digest not in registered_hashes
        ):
            raise ValueError("registered SHORT prepared input hash is not one of the captured bytes")
    if source_hash not in prepared.input_hashes.values():
        raise ValueError("registered SHORT prepared hashes omit the captured quantile source")
    return frames


def execute_registered_short_trial(
    plan: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
    receipt: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    prepared_inputs: RegisteredShortInputsProtocol,
) -> RegisteredShortExecution:
    """Execute prepared SHORT masks through actual Backtrader orders and exits.

    ``prepared_inputs`` must come from the separate registered worker. No
    trade list or outcome labels are accepted as execution input. The caller
    must durably claim the receipt before this function is invoked.
    """
    if not isinstance(inputs, RegisteredTrialInputs):
        raise TypeError("registered SHORT execution requires RegisteredTrialInputs captured bytes")
    candidate_id, regime_id = _candidate_identity(plan)
    identity = _verify_trial_claim(plan, trial_spec, receipt)
    _verify_executable_source_bindings(plan, inputs)
    frame_codec = (
        _raw_control_frames_serializer(plan, inputs=inputs)
        if "raw_control_replay" in plan
        else None
    )
    contract, engine_config = _execution_contract(plan, trial_spec)
    frames = _validate_prepared_inputs(
        plan,
        prepared_inputs,
        inputs,
        candidate_id=candidate_id,
        regime_id=regime_id,
    )

    engine_result = run_engine(frames, **engine_config)
    observed_available_at = _observed_availability_for_trace(
        frames,
        prepared_inputs.observed_available_at,
        unknown_ohlcv_availability=plan.get("input_time_policy", {}).get(
            "unknown_ohlcv_availability", "require_observed"
        ),
    )
    trace = bind_decision_trace(
        engine_result,
        frames,
        identity,
        observed_available_at=observed_available_at,
    )
    engine_frames_snapshot_base64 = _serialize_raw_control_frames(
        plan,
        inputs,
        frames,
        trace.engine_input_hash,
        codec=frame_codec,
    )
    ledger_rows: list[dict[str, Any]] = []
    from analysis.strategy_factory import research_governance as gov

    for raw in engine_result["trades"]:
        row = dict(raw)
        row["aggregate_round_trip_cost_bps"] = float(contract["round_trip_cost_bps"])
        row["funding_status"] = "NOT_MODELED"
        row["trade_id"] = gov.digest(
            {
                "candidate_id": identity.candidate_id,
                "strategy_identity_hash": identity.identity_hash,
                "symbol": row.get("symbol"),
                "side": row.get("side"),
                "signal_time": row.get("signal_time"),
                "entry_time": row.get("entry_time"),
                "exit_time": row.get("exit_time"),
            }
        )
        ledger_rows.append(row)

    return RegisteredShortExecution(
        prepared_inputs=prepared_inputs,
        engine_result=engine_result,
        decision_trace=trace,
        ledger_rows=tuple(ledger_rows),
        status="RESEARCH_MORE",
        reason=(
            "registered rolling-raw SHORT signals were executed through the shared lifecycle; "
            "funding, position sizing, portfolio risk, independent signal verification, "
            "and scientific acceptance remain unresolved"
        ),
        cost_model={
            "aggregate_round_trip_cost_bps": 20.0,
            "funding_model": "excluded_raw_diagnostic",
            "funding_status": "NOT_MODELED",
        },
        sizing_diagnostics={
            "status": "DIAGNOSTIC_ONLY",
            "policy": "fixed_unit_diagnostic_only",
            "engine_notional": 1000.0,
        },
        risk_diagnostics={"status": "DIAGNOSTIC_ONLY", "portfolio_risk": "NOT_MODELED"},
        engine_frames_snapshot_base64=engine_frames_snapshot_base64,
    )


def validate_registered_short_execution_artifacts(
    root: str | Path,
    result: Mapping[str, Any],
    receipt: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> None:
    """Verify the persisted SHORT trace, execution, and trade ledger bindings."""
    from analysis.strategy_factory import research_governance as gov

    candidate_id, _regime_id = _candidate_identity(plan)
    if not isinstance(receipt, Mapping):
        raise ValueError("registered SHORT artifact validation requires its durable receipt")
    trial_specs = gov._trial_specs_by_id(dict(plan))
    trial_spec = trial_specs.get(receipt.get("trial_id")) if trial_specs is not None else None
    if trial_spec is None:
        raise ValueError("registered SHORT preregistered trial spec is missing")
    if (
        type(plan.get("seed")) is not int
        or plan["seed"] != MODEL_SEED
        or type(trial_spec.get("seed")) is not int
        or trial_spec["seed"] != MODEL_SEED
    ):
        raise ValueError("registered SHORT artifact plan/trial seed must equal the fixed raw-model seed")
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    contract, _engine_config = _execution_contract(plan, trial_spec)
    if (
        identity.candidate_id != candidate_id
        or identity.candidate_version != SHORT_REGISTERED_EXECUTION_VERSION
        or receipt.get("strategy_identity_hash") != identity.identity_hash
        or receipt.get("parameter_hash") != trial_spec.get("trial_config_hash")
        or trial_spec.get("trial_config_hash") != gov.digest(
            {"parameters": trial_spec["parameters"], "seed": trial_spec["seed"]}
        )
    ):
        raise ValueError("registered SHORT receipt, identity, and preregistered config disagree")

    artifacts = result.get("execution_artifacts")
    expected_artifact_keys = {"execution", "decision_trace", "ledger"}
    if "raw_control_replay" in plan:
        expected_artifact_keys.add("engine_frames_snapshot")
    if not isinstance(artifacts, Mapping) or set(artifacts) != expected_artifact_keys:
        raise ValueError("registered SHORT result is missing execution evidence artifacts")
    execution = gov._read_verified_json(root, artifacts["execution"])
    trace_payload = gov._read_verified_json(root, artifacts["decision_trace"])
    ledger = gov._read_verified_json(root, artifacts["ledger"])
    identity_fields = {
        "experiment_id": plan["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": identity.candidate_id,
        "candidate_version": identity.candidate_version,
        "strategy_identity_hash": identity.identity_hash,
    }
    if result.get("status") != "RESEARCH_MORE":
        raise ValueError("registered SHORT execution cannot imply PASS or quality acceptance")
    _validate_diagnostic_train_observations(result)
    if (
        execution.get("artifact_kind") != "registered_short_execution"
        or execution.get("schema_version") != SHORT_REGISTERED_EXECUTION_VERSION
        or execution.get("execution_version") != SHORT_REGISTERED_EXECUTION_VERSION
        or any(execution.get(key) != value for key, value in identity_fields.items())
    ):
        raise ValueError("registered SHORT execution artifact identity/schema mismatch")
    if execution.get("execution_hash") != gov.digest(
        {key: value for key, value in execution.items() if key != "execution_hash"}
    ):
        raise ValueError("registered SHORT execution artifact hash mismatch")
    if execution.get("execution_contract") != contract:
        raise ValueError("registered SHORT execution artifact differs from its preregistered contract")
    expected_inputs = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
        key=lambda item: (item["path"], item["sha256"]),
    )
    if execution.get("input_artifacts") != expected_inputs:
        raise ValueError("registered SHORT execution inputs differ from immutable plan inputs")
    source_artifacts = plan.get("executable_source_artifacts")
    if not isinstance(source_artifacts, Mapping) or set(source_artifacts) != set(identity.executable_sources):
        raise ValueError("registered SHORT artifact plan source roles differ from StrategyIdentity")
    code_refs = [
        reference for reference in plan["inputs"]
        if isinstance(reference, Mapping) and reference.get("role") == "code"
    ]
    for role, source_path in _IDENTITY_SOURCE_PATHS.items():
        reference = source_artifacts.get(role)
        if (
            not isinstance(reference, Mapping)
            or reference.get("path") != source_path
            or reference.get("sha256") != identity.executable_sources[role]
        ):
            raise ValueError(f"registered SHORT {role} role is not bound to its fixed source")
        matches = [
            item for item in code_refs
            if item.get("path") == source_path and item.get("sha256") == reference.get("sha256")
        ]
        if len(matches) != 1:
            raise ValueError(f"registered SHORT {role} source snapshot is missing or ambiguous")
    if (
        execution.get("decision_trace_artifact") != artifacts["decision_trace"]
        or execution.get("ledger_artifact") != artifacts["ledger"]
    ):
        raise ValueError("registered SHORT execution does not bind the exact trace and ledger")
    if (
        execution.get("point_in_time_status") != "NOT_VALIDATED"
        or execution.get("cost_model")
        != {
            "aggregate_round_trip_cost_bps": 20.0,
            "funding_model": "excluded_raw_diagnostic",
            "funding_status": "NOT_MODELED",
        }
        or not isinstance(execution.get("sizing_diagnostics"), Mapping)
        or execution["sizing_diagnostics"].get("status") != "DIAGNOSTIC_ONLY"
        or not isinstance(execution.get("risk_diagnostics"), Mapping)
        or execution["risk_diagnostics"].get("status") != "DIAGNOSTIC_ONLY"
    ):
        raise ValueError("registered SHORT execution artifact overstates timing, costs, sizing, or risk")

    trace = deserialize_decision_trace(
        trace_payload,
        expected_strategy_identity_hash=identity.identity_hash,
        expected_engine_input_hash=execution.get("engine_input_hash"),
    )
    if execution.get("availability_basis") != trace.availability_basis:
        raise ValueError("registered SHORT execution availability basis differs from its decision trace")
    if (
        trace.trace_hash != execution.get("decision_trace_hash")
        or len(trace.rows) != execution.get("decision_count")
    ):
        raise ValueError("registered SHORT decision trace hash/count mismatch")
    if "raw_control_replay" in plan:
        _validate_raw_control_snapshot(root, plan, artifacts, execution, trace)
    scope = plan["scope"]
    start, end = pd.Timestamp(scope["start"]), pd.Timestamp(scope["end"])
    if (
        start.tzinfo is None
        or end.tzinfo is None
        or start.utcoffset().total_seconds() != 0
        or end.utcoffset().total_seconds() != 0
    ):
        raise ValueError("registered SHORT scope must use UTC boundaries")
    clock = pd.date_range(start, end, freq="1h", inclusive="left")
    expected_keys = {
        (symbol, stamp.isoformat())
        for symbol in SYMBOLS
        for stamp in clock
    }
    if {(row.record.symbol, row.record.bar_open) for row in trace.rows} != expected_keys:
        raise ValueError("registered SHORT trace does not cover every registered symbol/bar")
    if set(execution.get("context_point_in_time", {})) != set(SYMBOLS):
        raise ValueError("registered SHORT context availability map does not cover the scope")

    rolling_evidence = execution.get("rolling_evidence")
    registration_evidence = execution.get("registration_evidence")
    claimed_quantiles = (
        registration_evidence.get("quantiles")
        if isinstance(registration_evidence, Mapping)
        else None
    )
    if not isinstance(claimed_quantiles, Mapping):
        raise ValueError("registered SHORT execution is missing registered rolling quantiles")
    from analysis.strategy_factory.registered_short_input_adapter import (
        _preregistered_quantiles,
        _quantile_source_ref,
        validate_registered_short_rolling_evidence,
    )

    quantile_source_ref = _quantile_source_ref(plan.get("inputs", []))
    quantile_source = gov._read_verified_json(
        Path(root),
        {"path": quantile_source_ref["path"], "sha256": quantile_source_ref["sha256"]},
    )
    expected_quantiles = _preregistered_quantiles(
        quantile_source,
        regime_id=_regime_id,
    )
    if dict(claimed_quantiles) != expected_quantiles:
        raise ValueError("registered SHORT execution quantiles disagree with the hash-verified source")

    validated_rolling_evidence = validate_registered_short_rolling_evidence(
        rolling_evidence,
        expected_index=clock,
        regime_id=_regime_id,
        embargo_bars=plan.get("split", {}).get("embargo_bars"),
        quantiles=expected_quantiles,
        final_inference_policy=plan.get("execution", {}).get("rolling_final_inference_policy", "require_complete"),
    )
    if execution.get("rolling_evidence_hash") != gov.digest(validated_rolling_evidence):
        raise ValueError("registered SHORT rolling evidence hash is missing or mismatched")
    first_inference = min(
        pd.Timestamp(item["inference_interval"]["start"])
        for item in validated_rolling_evidence
    )
    for symbol in SYMBOLS:
        warmup_setups = [
            row.setup
            for row in trace.rows
            if row.record.symbol == symbol
            and pd.Timestamp(row.record.bar_open) < first_inference
        ]
        if any(warmup_setups):
            raise ValueError(
                f"registered SHORT {symbol} trace contains setup before first fitted inference fold"
            )
    for fold in validated_rolling_evidence:
        interval = fold["inference_interval"]
        fold_start = pd.Timestamp(interval["start"])
        fold_end = pd.Timestamp(interval["end_exclusive"])
        fold_trace_rows = [
            row
            for row in trace.rows
            if row.record.symbol == fold["symbol"]
            and fold_start <= pd.Timestamp(row.record.bar_open) < fold_end
        ]
        actual_setup_count = sum(1 for row in fold_trace_rows if row.setup)
        interval_rows = int((fold_end - fold_start) / pd.Timedelta(hours=1))
        outside_scope_rows = interval_rows - len(fold_trace_rows)
        if (
            type(fold.get("registered_scope_rows")) is not int
            or type(fold.get("registered_scope_setup_rows")) is not int
            or fold.get("registered_scope_rows") != len(fold_trace_rows)
            or fold.get("registered_scope_setup_rows") != actual_setup_count
            or outside_scope_rows < 0
            or interval["setup_rows"] < actual_setup_count
            or interval["setup_rows"] > actual_setup_count + outside_scope_rows
        ):
            raise ValueError(
                "registered SHORT rolling fold setup counts disagree with the bound decision trace"
            )

    engine_decisions = execution.get("engine_decisions")
    if not isinstance(engine_decisions, list) or len(engine_decisions) != len(trace.rows):
        raise ValueError("registered SHORT engine decision list is malformed")
    expected_decisions = {
        (row.record.symbol, row.record.bar_open): {
            "symbol": row.record.symbol,
            "bar_open": row.record.bar_open,
            "bar_close": row.record.bar_close,
            "decision_at": row.record.decision_at,
            "decision": row.record.decision,
            "reason": row.record.reason,
            "setup": row.setup,
            # The engine decision is made on the bar-close assumption. The
            # bound trace independently records observed source receipt time.
            "availability_basis": AVAILABILITY_BASIS,
        }
        for row in trace.rows
    }
    actual_decisions: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in engine_decisions:
        if not isinstance(row, Mapping):
            raise ValueError("registered SHORT engine decision row is malformed")
        key = (row.get("symbol"), row.get("bar_open"))
        if key in actual_decisions:
            raise ValueError("registered SHORT engine decision list contains duplicates")
        actual_decisions[key] = row
    if actual_decisions != expected_decisions:
        raise ValueError("registered SHORT engine decisions disagree with the bound trace")

    if (
        not isinstance(ledger, Mapping)
        or ledger.get("artifact_kind") != "registered_short_trade_ledger"
        or ledger.get("schema_version") != "registered_short_trade_ledger_v1"
        or any(ledger.get(key) != value for key, value in identity_fields.items())
    ):
        raise ValueError("registered SHORT trade ledger identity/schema mismatch")
    rows, engine_trades = ledger.get("rows"), execution.get("engine_trades")
    if (
        not isinstance(rows, list)
        or not isinstance(engine_trades, list)
        or len(rows) != len(engine_trades)
        or execution.get("trade_count") != len(rows)
        or ledger.get("ledger_hash")
        != gov.digest({key: value for key, value in ledger.items() if key != "ledger_hash"})
    ):
        raise ValueError("registered SHORT trade ledger hash/count mismatch")
    seen_trade_ids: set[str] = set()
    for raw, row in zip(engine_trades, rows, strict=True):
        if not isinstance(raw, Mapping) or not isinstance(row, Mapping):
            raise ValueError("registered SHORT ledger contains a malformed trade")
        if any(row.get(key) != value for key, value in raw.items()):
            raise ValueError("registered SHORT ledger row differs from shared engine trade")
        expected_id = gov.digest(
            {
                "candidate_id": identity.candidate_id,
                "strategy_identity_hash": identity.identity_hash,
                "symbol": row.get("symbol"),
                "side": row.get("side"),
                "signal_time": row.get("signal_time"),
                "entry_time": row.get("entry_time"),
                "exit_time": row.get("exit_time"),
            }
        )
        if row.get("trade_id") != expected_id or expected_id in seen_trade_ids:
            raise ValueError("registered SHORT trade identity is missing or duplicated")
        seen_trade_ids.add(expected_id)
        entry, exit_ = row.get("entry_price"), row.get("exit_price")
        gross, net = row.get("gross_return_bps"), row.get("net_return_bps")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in (entry, exit_, gross, net)
        ) or float(entry) <= 0.0 or float(exit_) <= 0.0:
            raise ValueError("registered SHORT trade prices/returns are malformed")
        expected_gross = -(float(exit_) / float(entry) - 1.0) * 10_000.0
        if (
            row.get("side") != "SHORT"
            or not math.isclose(float(gross), expected_gross, rel_tol=0.0, abs_tol=1e-8)
            or not math.isclose(float(net), expected_gross - 20.0, rel_tol=0.0, abs_tol=1e-8)
            or row.get("aggregate_round_trip_cost_bps") != 20.0
            or row.get("funding_status") != "NOT_MODELED"
            or "funding_pnl_bps" in row
        ):
            raise ValueError("registered SHORT trade cost/funding arithmetic mismatch")
        signal_time = pd.Timestamp(row.get("signal_time"))
        entry_time = pd.Timestamp(row.get("entry_time"))
        exit_time = pd.Timestamp(row.get("exit_time"))
        if (
            entry_time - signal_time != pd.Timedelta(hours=1)
            or exit_time - signal_time != pd.Timedelta(hours=97)
            or row.get("bars_held") != 96
        ):
            raise ValueError("registered SHORT trade does not match next-open H96 lifecycle timing")


def execute_registered_short_trial_isolated(
    plan: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
    receipt: Mapping[str, Any],
    code_inputs: RegisteredTrialInputs,
    *,
    project_root: str | Path,
) -> Mapping[str, Any]:
    """Reverify captured inputs and prepare/execute SHORT in a fresh process.

    Only captured code bytes are loaded in the parent. The child validates the
    complete plan/input set after the durable claim, prepares RegisteredShortInputs
    from the verified bytes, and then calls the direct execution bridge.
    """
    _verify_executable_source_bindings(plan, code_inputs)
    root = Path(project_root).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="tradebotu-short-trial-") as temporary:
        source_root = Path(temporary).resolve(strict=True)
        for reference in plan["inputs"]:
            if reference.get("role") != "code":
                continue
            entry = code_inputs.require(reference)
            relative = str(reference.get("path", "")).replace("\\", "/")
            parts = relative.split("/")
            if not relative or relative.startswith("/") or any(part in {"", ".", ".."} for part in parts):
                raise ValueError("registered SHORT code input path is not safe and relative")
            target = source_root.joinpath(*parts)
            try:
                target.resolve().relative_to(source_root)
            except ValueError as exc:
                raise ValueError("registered SHORT code input escaped isolated source tree") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(entry.verified_bytes)

        request_path = source_root / "trial_request.json"
        output_path = source_root / "trial_output.json"
        request_path.write_text(
            json.dumps(
                {
                    "project_root": str(root),
                    "plan": plan,
                    "trial_spec": trial_spec,
                    "receipt": receipt,
                    "output_path": str(output_path),
                },
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        child = r'''import importlib.machinery, json, os, sys, types
from pathlib import Path
source_root = Path(sys.argv[1]).resolve(strict=True)
project_root = Path(sys.argv[2]).resolve(strict=True)
sys.path.insert(0, str(source_root))
filtered = []
for item in sys.path[1:]:
    if not item:
        continue
    try:
        if Path(item).resolve() == project_root:
            continue
    except OSError:
        pass
    filtered.append(item)
sys.path[:] = [str(source_root), *filtered]
os.chdir(source_root)
def package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = [str(path)]
    sys.modules[name] = module
package("analysis", source_root / "analysis")
package("analysis.strategy_factory", source_root / "analysis" / "strategy_factory")
package("data", source_root / "data")
request = json.loads((source_root / "trial_request.json").read_text(encoding="utf-8"))
try:
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from analysis.strategy_factory.registered_short_input_adapter import prepare_registered_short_inputs
    from analysis.strategy_factory.registered_short_execution import execute_registered_short_trial
    plan = request["plan"]
    project_root = Path(request["project_root"])
    gov.validate_plan(plan, project_root)
    inputs = verify_registered_inputs(project_root, plan["inputs"])
    prepared = prepare_registered_short_inputs(plan, inputs)
    result = execute_registered_short_trial(plan, request["trial_spec"], request["receipt"], inputs, prepared)
    payload = result.to_payload()
except Exception as exc:
    payload = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
def json_default(value):
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    raise TypeError(f"unsupported JSON value {type(value).__name__}")
Path(request["output_path"]).write_text(
    json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, default=json_default),
    encoding="utf-8",
)
'''
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(source_root)
        environment["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
        completed = subprocess.run(
            [sys.executable, "-c", child, str(source_root), str(root)],
            cwd=source_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not output_path.is_file():
            detail = (completed.stderr or completed.stdout or "isolated SHORT worker exited without a result")[-4000:]
            raise RuntimeError(f"isolated registered SHORT worker failed: {detail}")
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("isolated registered SHORT worker returned malformed output") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("isolated registered SHORT worker output must be an object")
        if payload.get("status") == "ERROR":
            raise RuntimeError(payload.get("reason", "isolated registered SHORT worker error"))
        if payload.get("status") != "RESEARCH_MORE":
            raise RuntimeError("isolated registered SHORT worker returned an unsupported status")
        return payload


__all__ = [
    "RegisteredShortExecution",
    "RegisteredShortInputsProtocol",
    "SHORT_CANDIDATE_SEMANTICS",
    "SHORT_ENGINE_CONFIG",
    "SHORT_EXECUTION_CONTRACT",
    "SHORT_REGISTERED_EXECUTION_VERSION",
    "SHORT_REGISTERED_REGIMES",
    "execute_registered_short_trial",
    "execute_registered_short_trial_isolated",
    "validate_registered_short_execution_artifacts",
]
