from __future__ import annotations

import base64
import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from analysis.pipeline_contracts import STRATEGY_IDENTITY_SCHEMA_VERSION, canonical_hash, strategy_definition_inputs
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_long_execution import (
    LONG_REGISTERED_EXECUTION_VERSION,
    _IDENTITY_SOURCE_PATHS,
    _REQUIRED_RUNTIME_SOURCE_PATHS,
    execute_registered_long_trial,
    validate_registered_long_execution_artifacts,
)
from analysis.strategy_factory import registered_long_execution as long_execution_module
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from tests.test_registered_long_input_adapter import _fixture


ROOT = Path(__file__).resolve().parents[1]
_RAW_CONTROL_IMPLEMENTATION_PATH = "analysis/strategy_factory/registered_control_replay.py"
_RAW_CONTROL_SERIALIZER_PATH = "analysis/strategy_factory/registered_control_frames.py"


def _add_raw_control_replay(tmp_path: Path, plan: dict, refs: list[dict]):
    captured = {}
    for relative in (_RAW_CONTROL_IMPLEMENTATION_PATH, _RAW_CONTROL_SERIALIZER_PATH):
        raw = (ROOT / relative).read_bytes()
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        reference = {
            "path": relative,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "role": "code",
        }
        refs.append(reference)
        captured[relative] = reference
    plan["inputs"] = refs
    plan["raw_control_replay"] = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 1,
        "seed": 0,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": {
            "path": _RAW_CONTROL_IMPLEMENTATION_PATH,
            "sha256": captured[_RAW_CONTROL_IMPLEMENTATION_PATH]["sha256"],
        },
        "frames_serializer_artifact": {
            "path": _RAW_CONTROL_SERIALIZER_PATH,
            "sha256": captured[_RAW_CONTROL_SERIALIZER_PATH]["sha256"],
        },
    }
    plan["execution"] = {"timing_source_window_id": "full_scope"}
    return verify_registered_inputs(tmp_path, refs)


def _identity_payload(candidate_version: str, source_hashes: dict[str, str], refs) -> dict:
    value = {
        "schema_version": STRATEGY_IDENTITY_SCHEMA_VERSION,
        "candidate_id": IDS[0],
        "candidate_version": candidate_version,
        "blueprint_hash": "a" * 64,
        "execution_profile_hash": "b" * 64,
        "parameter_hash": "c" * 64,
        "executable_sources": dict(source_hashes),
        "definition_inputs": strategy_definition_inputs(refs),
    }
    value["identity_hash"] = canonical_hash(value)
    return value


def _execution_fixture(
    tmp_path: Path,
    *,
    observed_ohlcv_availability: bool = True,
    scope_bars: int = 100,
):
    plan, refs, _ = _fixture(
        tmp_path,
        naive_context=False,
        observed_ohlcv_availability=observed_ohlcv_availability,
        history_bars=max(400, 251 + scope_bars),
        scope_bars=scope_bars,
    )
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    project_root = Path(__file__).resolve().parents[1]
    source_hash_by_path = {}
    for relative in sorted(_REQUIRED_RUNTIME_SOURCE_PATHS):
        source = project_root / relative
        content = source.read_bytes()
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        sha256 = hashlib.sha256(content).hexdigest()
        source_hash_by_path[relative] = sha256
        refs.append({"path": relative, "sha256": sha256, "role": "code"})
    source_hashes = {
        role: source_hash_by_path[relative]
        for role, relative in _IDENTITY_SOURCE_PATHS.items()
    }
    identity = _identity_payload(LONG_REGISTERED_EXECUTION_VERSION, source_hashes, refs)
    plan["strategy_identity"] = identity
    plan["executable_source_artifacts"] = {
        role: {"path": relative, "sha256": source_hashes[role]}
        for role, relative in _IDENTITY_SOURCE_PATHS.items()
    }
    plan["inputs"] = refs
    extension = {symbol: None for symbol in SYMBOLS}
    parameters = {
        "execution_contract": {
            "side": "LONG",
            "delay": 4,
            "horizon": 48,
            "extensions": extension,
            "loss_pause": True,
            "legacy_reservations": False,
            "exit_mode": "next_open",
            "fee_bps_per_side": 5.0,
            "slippage_bps_per_side": 5.0,
            "funding_model": "excluded_raw_diagnostic",
        }
    }
    seed = 20260925
    trial_spec = {
        "trial_id": "long-raw-integration",
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": seed}),
    }
    plan["trial_specs"] = [trial_spec]
    plan["selection"] = {"max_trials": 1}
    receipt = {
        "trial_id": trial_spec["trial_id"],
        "parameter_hash": trial_spec["trial_config_hash"],
        "strategy_identity_hash": identity["identity_hash"],
    }
    return plan, refs, trial_spec, receipt


def test_registered_long_execution_runs_one_engine_and_binds_every_decision(tmp_path, monkeypatch):
    plan, refs, trial_spec, receipt = _execution_fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    import analysis.strategy_factory.registered_long_execution as execution

    original = execution.run_engine
    calls = []

    def count_engine(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(execution, "run_engine", count_engine)
    result = execute_registered_long_trial(plan, trial_spec, receipt, inputs)

    assert len(calls) == 1
    assert result.status == "RESEARCH_MORE"
    assert result.cost_model["funding_status"] == "NOT_MODELED"
    assert result.decision_trace.strategy_identity.identity_hash == plan["strategy_identity"]["identity_hash"]
    assert result.decision_trace.engine_input_hash == result.engine_result["engine_input_hash"]
    assert len(result.decision_trace.rows) == sum(len(frame) for frame in result.prepared_inputs.engine_frames.values())
    assert len(result.engine_result["decisions"]) == len(result.decision_trace.rows)
    assert result.decision_trace.availability_basis == "observed-receipt"
    assert result.prepared_inputs.point_in_time_status == "NOT_VALIDATED"
    assert result.engine_frames_snapshot_base64 is None
    assert len(result.ledger_rows) == len(result.engine_result["trades"])
    for row in result.ledger_rows:
        assert row["net_return_bps"] == pytest.approx(
            row["gross_return_bps"] - row["fee_bps"] - row["slippage_bps"]
        )
        assert row["funding_status"] == "NOT_MODELED"


def test_registered_long_execution_unknown_availability_is_assumed_diagnostic_only(tmp_path):
    plan, refs, trial_spec, receipt = _execution_fixture(
        tmp_path,
        observed_ohlcv_availability=False,
    )
    plan["input_time_policy"][
        "unknown_ohlcv_availability"
    ] = "bar_close_assumed_diagnostic_only"
    inputs = verify_registered_inputs(tmp_path, refs)

    result = execute_registered_long_trial(plan, trial_spec, receipt, inputs)

    assert result.status == "RESEARCH_MORE"
    assert result.prepared_inputs.point_in_time_status == "NOT_VALIDATED"
    assert result.decision_trace.availability_basis == "bar-close-assumed"
    assert all(record.available_at is None for record in result.decision_trace.records)


def test_registered_long_snapshot_is_conditional_and_roundtrips_exact_engine_frames(tmp_path):
    plan, refs, trial_spec, receipt = _execution_fixture(tmp_path)
    inputs = _add_raw_control_replay(tmp_path, plan, refs)

    result = execute_registered_long_trial(plan, trial_spec, receipt, inputs)

    encoded = result.engine_frames_snapshot_base64
    assert isinstance(encoded, str)
    serialized = base64.b64decode(encoded, validate=True)
    from analysis.strategy_factory.registered_control_frames import (
        deserialize_engine_frames,
        hash_engine_inputs,
        serialize_engine_frames,
    )

    assert serialized == serialize_engine_frames(result.prepared_inputs.engine_frames)
    decoded = deserialize_engine_frames(serialized)
    assert hash_engine_inputs(decoded) == result.decision_trace.engine_input_hash


@pytest.mark.parametrize("pin_problem", ["missing", "tampered", "unregistered"])
def test_registered_long_raw_control_snapshot_fails_closed_on_serializer_pin(
    tmp_path, pin_problem
):
    plan, refs, trial_spec, receipt = _execution_fixture(tmp_path)
    inputs = _add_raw_control_replay(tmp_path, plan, refs)
    if pin_problem == "missing":
        plan["raw_control_replay"].pop("frames_serializer_artifact")
    elif pin_problem == "tampered":
        plan["raw_control_replay"]["frames_serializer_artifact"]["sha256"] = "f" * 64
    else:
        plan["inputs"] = [
            item for item in plan["inputs"] if item["path"] != _RAW_CONTROL_SERIALIZER_PATH
        ]

    with pytest.raises(ValueError, match="serializer pin"):
        execute_registered_long_trial(plan, trial_spec, receipt, inputs)


def test_registered_long_snapshot_validator_requires_conditional_artifact_reference(tmp_path):
    plan, refs, _trial_spec, receipt = _execution_fixture(tmp_path)
    _add_raw_control_replay(tmp_path, plan, refs)

    with pytest.raises(ValueError, match="missing its execution evidence artifacts"):
        validate_registered_long_execution_artifacts(
            tmp_path,
            {"execution_artifacts": {"execution": {}, "decision_trace": {}, "ledger": {}}},
            receipt,
            plan,
        )


def test_registered_long_snapshot_validator_reads_verified_snapshot_and_binds_reference(tmp_path):
    plan, refs, trial_spec, receipt = _execution_fixture(tmp_path)
    inputs = _add_raw_control_replay(tmp_path, plan, refs)
    result = execute_registered_long_trial(plan, trial_spec, receipt, inputs)
    snapshot = base64.b64decode(result.engine_frames_snapshot_base64, validate=True)
    snapshot_path = tmp_path / "synthetic" / "engine_frames_snapshot.zip"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_bytes(snapshot)
    reference = {
        "path": "synthetic/engine_frames_snapshot.zip",
        "sha256": hashlib.sha256(snapshot).hexdigest(),
    }
    artifacts = {"engine_frames_snapshot": reference}
    execution = {
        "engine_frames_snapshot_artifact": reference,
        "engine_input_hash": result.decision_trace.engine_input_hash,
    }

    long_execution_module._validate_raw_control_snapshot(
        tmp_path, plan, artifacts, execution, result.decision_trace
    )
    with pytest.raises(ValueError, match="does not bind its exact engine frame snapshot"):
        long_execution_module._validate_raw_control_snapshot(
            tmp_path,
            plan,
            artifacts,
            {**execution, "engine_frames_snapshot_artifact": {**reference, "sha256": "b" * 64}},
            result.decision_trace,
        )


def test_registered_long_validator_accepts_only_bound_train_diagnostic_shape():
    long_execution_module._validate_diagnostic_train_observations(
        {"train_score": None, "train_observations_artifact": None}
    )
    long_execution_module._validate_diagnostic_train_observations(
        {
            "train_score": 12.5,
            "score_window": "train_only",
            "train_observations_artifact": {
                "path": "synthetic/train_observations.json",
                "sha256": "a" * 64,
            },
        }
    )
    with pytest.raises(ValueError, match="train-only observation artifact"):
        long_execution_module._validate_diagnostic_train_observations(
            {"train_score": 12.5, "train_observations_artifact": None}
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("funding_model", "cash_timed", "does not support funding_model"),
        ("exit_mode", "close", "does not support exit_mode"),
    ],
)
def test_registered_long_execution_rejects_unimplemented_economic_or_timing_policy(
    tmp_path, monkeypatch, field, value, message
):
    plan, refs, trial_spec, receipt = _execution_fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    trial_spec["parameters"]["execution_contract"][field] = value
    trial_spec["trial_config_hash"] = gov.digest(
        {"parameters": trial_spec["parameters"], "seed": trial_spec["seed"]}
    )
    plan["trial_specs"] = [trial_spec]
    receipt["parameter_hash"] = trial_spec["trial_config_hash"]

    import analysis.strategy_factory.registered_long_execution as execution

    def forbidden_engine(*args, **kwargs):
        pytest.fail("unsupported registered execution contract reached the engine")

    monkeypatch.setattr(execution, "run_engine", forbidden_engine)
    with pytest.raises(ValueError, match=message):
        execute_registered_long_trial(plan, trial_spec, receipt, inputs)


@pytest.mark.parametrize(
    "condition",
    [
        {"feature": "oi6", "operator": "le", "threshold": 0.0},
        {"feature": "shock", "operator": "ge", "threshold": 0.0},
    ],
)
def test_registered_long_extension_cannot_pass_on_missing_context_sentinel(tmp_path, condition):
    plan, _refs, trial_spec, receipt = _execution_fixture(tmp_path)
    trial_spec["parameters"]["execution_contract"]["extensions"]["BTC"] = {
        "horizon": 72,
        "conditions": [condition],
    }
    trial_spec["trial_config_hash"] = gov.digest(
        {"parameters": trial_spec["parameters"], "seed": trial_spec["seed"]}
    )
    plan["trial_specs"] = [trial_spec]
    receipt["parameter_hash"] = trial_spec["trial_config_hash"]
    inputs = verify_registered_inputs(tmp_path, plan["inputs"])

    with pytest.raises(ValueError, match="can pass on unavailable"):
        execute_registered_long_trial(plan, trial_spec, receipt, inputs)


def test_registered_long_execution_rejects_source_drift(tmp_path):
    plan, refs, trial_spec, receipt = _execution_fixture(tmp_path)
    drift_path = "research/features/regimes.py"
    reference = next(item for item in refs if item["path"] == drift_path)
    source_path = tmp_path / drift_path
    source_path.write_bytes(source_path.read_bytes() + b"\\n# drift\\n")
    reference["sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    plan["inputs"] = refs
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="not uniquely registered|source drifted"):
        execute_registered_long_trial(plan, trial_spec, receipt, inputs)
