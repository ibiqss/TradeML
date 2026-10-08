import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis.pipeline_contracts import (
    STRATEGY_IDENTITY_SCHEMA_VERSION,
    canonical_hash,
)
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_short_execution import (
    SHORT_CANDIDATE_SEMANTICS,
    SHORT_ENGINE_CONFIG,
    SHORT_EXECUTION_CONTRACT,
    SHORT_REGISTERED_EXECUTION_VERSION,
    _IDENTITY_SOURCE_PATHS,
    _QUANTILE_SOURCE_KIND,
    _QUANTILE_SOURCE_PATH,
    _REQUIRED_RUNTIME_SOURCE_PATHS,
    execute_registered_short_trial,
    execute_registered_short_trial_isolated,
    validate_registered_short_execution_artifacts,
)
from analysis.strategy_factory.registered_short_signal_generator import (
    BASE_FEATURES,
    MIN_CALIBRATION_ROWS,
    MIN_TRAIN_ROWS,
    MODEL_PARAMETERS,
    MODEL_SEED,
)
from analysis.strategy_factory.registered_trial_inputs import (
    RegisteredTrialInputs,
    VerifiedRegisteredInput,
)
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS


ROOT = Path(__file__).resolve().parents[1]
_RAW_CONTROL_IMPLEMENTATION_PATH = "analysis/strategy_factory/registered_control_replay.py"
_RAW_CONTROL_SERIALIZER_PATH = "analysis/strategy_factory/registered_control_frames.py"


def _canonical_source(regime: str) -> bytes:
    quantiles = {symbol: 0.65 + index * 0.05 for index, symbol in enumerate(SYMBOLS)}
    payload = {
        "schema_version": "short_70k_causal_ranker_v1",
        "report": "SHORT_70K_CAUSAL_RANKER",
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "canonical_validation": [
            {
                "spec": {
                    "experiment_id": f"short_70k_causal_ranker_{regime}_96",
                    "candidate_id": "SHORT_70K_CAUSAL_RANKER",
                    "candidate_version": "short_70k_causal_ranker_v1",
                    "side": "SHORT",
                    "timeframe": "1h",
                    "regime_id": regime,
                    "symbols": list(SYMBOLS),
                    "execution_profile": {"horizon_bars": 96, "entry_latency_bars": 0},
                    "exit_spec": {"horizon_bars": 96, "stop_atr_mult": None, "target_rr": None},
                },
                "mechanism_research": {
                    "regime": regime,
                    "horizon_bars": 96,
                    "selected_by_symbol": {
                        symbol: {"quantile": quantiles[symbol]} for symbol in SYMBOLS
                    },
                },
            }
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _identity(candidate_id: str, source_hashes: dict[str, str], source_hash: str) -> dict:
    value = {
        "schema_version": STRATEGY_IDENTITY_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "blueprint_hash": "a" * 64,
        "execution_profile_hash": "b" * 64,
        "parameter_hash": "c" * 64,
        "executable_sources": dict(source_hashes),
        "definition_inputs": {_QUANTILE_SOURCE_KIND: source_hash},
    }
    value["identity_hash"] = canonical_hash(value)
    return value


def _materialize_registered_quantile_source(root: Path, inputs: RegisteredTrialInputs) -> None:
    entry = next(
        item for item in inputs.verified_inputs
        if item.reference.get("input_kind") == _QUANTILE_SOURCE_KIND
    )
    target = root / entry.reference["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(entry.verified_bytes)


def _extend_evidence_one_bar_around_scope(evidence, *, scope_start, scope_end):
    rows = int((scope_end - scope_start) / pd.Timedelta(hours=1))
    extended_start = scope_start - pd.Timedelta(hours=1)
    extended_end = scope_end + pd.Timedelta(hours=1)
    fit_cutoff = extended_start - pd.Timedelta(hours=100)
    max_available = fit_cutoff - pd.Timedelta(hours=4)
    extended = json.loads(json.dumps(list(evidence)))
    for fold in extended:
        fold["training_interval"] = {
            "start": (fit_cutoff - pd.Timedelta(hours=100)).isoformat(),
            "end_exclusive": fit_cutoff.isoformat(),
        }
        fold["training_max_label_available_at"] = max_available.isoformat()
        fold["training_max_label_available_at_plus_embargo"] = (
            max_available + pd.Timedelta(hours=3)
        ).isoformat()
        fold["fit_cutoff"] = fit_cutoff.isoformat()
        fold["calibration_interval"]["start"] = fit_cutoff.isoformat()
        fold["calibration_interval"]["end_exclusive"] = extended_start.isoformat()
        fold["inference_interval"].update(
            start=extended_start.isoformat(),
            end_exclusive=extended_end.isoformat(),
            regime_rows=rows,
            feature_rows=rows,
        )
        fold["fixed_parameters"]["inference_bars"] = rows + 2
        fold["fixed_parameters"]["step_bars"] = rows + 2
    return tuple(extended)


def _fixture(candidate_id: str = IDS[1], rows: int = 110):
    regime = "SIDEWAYS_LOWVOL" if candidate_id == IDS[1] else "TRANSITION"
    index = pd.date_range("2025-01-01", periods=rows, freq="1h", tz="UTC")
    end = index[-1] + pd.Timedelta(hours=1)

    source_raw = _canonical_source(regime)
    source_hash = hashlib.sha256(source_raw).hexdigest()
    refs: list[dict] = []
    captured: list[tuple[dict, bytes, Path]] = []
    path_hashes: dict[str, str] = {}
    for relative in sorted(_REQUIRED_RUNTIME_SOURCE_PATHS):
        raw = (ROOT / relative).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        path_hashes[relative] = digest
        ref = {"path": relative, "sha256": digest, "role": "code"}
        refs.append(ref)
        captured.append((ref, raw, ROOT / relative))
    source_ref = {
        "path": _QUANTILE_SOURCE_PATH,
        "sha256": source_hash,
        "role": "context",
        "input_kind": _QUANTILE_SOURCE_KIND,
    }
    refs.append(source_ref)
    captured.append((source_ref, source_raw, ROOT / _QUANTILE_SOURCE_PATH))

    source_hashes = {
        role: path_hashes[relative]
        for role, relative in _IDENTITY_SOURCE_PATHS.items()
    }
    identity = _identity(candidate_id, source_hashes, source_hash)
    parameters = {"execution_contract": dict(SHORT_EXECUTION_CONTRACT)}
    seed = 20260901
    trial_spec = {
        "trial_id": "short-raw-integration",
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": seed}),
    }
    plan = {
        "schema_version": "research_plan_v2",
        "seed": seed,
        "experiment_id": "synthetic-short-execution",
        "candidate_id": candidate_id,
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "scope": {
            "timeframe": "1h",
            "start": index[0].isoformat(),
            "end": end.isoformat(),
            "symbols": list(SYMBOLS),
            "regimes": [regime],
        },
        "strategy_identity": identity,
        "split": {"embargo_bars": 3},
        "executable_source_artifacts": {
            role: {"path": relative, "sha256": source_hashes[role]}
            for role, relative in _IDENTITY_SOURCE_PATHS.items()
        },
        "inputs": refs,
        "trial_specs": [trial_spec],
        "selection": {"max_trials": 1},
    }
    receipt = {
        "trial_id": trial_spec["trial_id"],
        "receipt_hash": "d" * 64,
        "parameter_hash": trial_spec["trial_config_hash"],
        "strategy_identity_hash": identity["identity_hash"],
    }

    input_object = RegisteredTrialInputs(
        tuple(
            VerifiedRegisteredInput(
                json.dumps(ref, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                path,
                raw,
            )
            for ref, raw, path in captured
        )
    )
    quantiles = {symbol: 0.65 + i * 0.05 for i, symbol in enumerate(SYMBOLS)}
    frames = {}
    for symbol in SYMBOLS:
        opens = np.full(rows, 100.0)
        if symbol == SYMBOLS[0] and rows > 97:
            opens[1] = 110.0
            opens[97] = 85.0
        closes = opens * 0.999
        # The signal candle closes at 100, then the actual entry opens at 110.
        # H96 parity must use open[t+1] and open[t+97], including this gap.
        if symbol == SYMBOLS[0]:
            closes[0] = 100.0
        high = np.maximum(opens, closes) * 1.01
        low = np.minimum(opens, closes) * 0.99
        setup = np.zeros(rows, dtype=bool)
        if symbol == SYMBOLS[0]:
            setup[:2] = True
        frames[symbol] = pd.DataFrame(
            {
                "open": opens,
                "high": high,
                "low": low,
                "close": closes,
                "volume": np.ones(rows),
                "setup": setup,
                "context_available": np.ones(rows, dtype=bool),
                "oi6": np.zeros(rows),
                "shock": np.zeros(rows),
            },
            index=index,
        )

    evidence = {
        "candidate_id": candidate_id,
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "candidate_semantics": dict(SHORT_CANDIDATE_SEMANTICS),
        "regime_id": regime,
        "scope": {
            "timeframe": "1h",
            "start": index[0].isoformat(),
            "end_exclusive": end.isoformat(),
            "rows_per_symbol": rows,
        },
        "quantile_source": {
            "path": _QUANTILE_SOURCE_PATH,
            "sha256": source_hash,
            "input_kind": _QUANTILE_SOURCE_KIND,
        },
        "quantiles": dict(quantiles),
        "split": {"embargo_bars": 3},
        "generator_config": {
            "horizon_bars": 96,
            "label_available_after_bars": 97,
            "round_trip_cost_bps": 20.0,
            "embargo_bars": 3,
            "fit_policy": "purged_rolling_refit",
        },
        "engine_config": dict(SHORT_ENGINE_CONFIG),
    }
    fit_cutoff = index[0] - pd.Timedelta(hours=100)
    max_available = fit_cutoff - pd.Timedelta(hours=4)
    rolling_evidence = tuple(
        {
            "symbol": symbol,
            "regime_id": regime,
            "fold": 1,
            "training_rows": 100,
            "training_interval": {
                "start": (fit_cutoff - pd.Timedelta(hours=100)).isoformat(),
                "end_exclusive": fit_cutoff.isoformat(),
            },
            "training_max_label_available_at": max_available.isoformat(),
            "training_max_label_available_at_plus_embargo": (
                max_available + pd.Timedelta(hours=3)
            ).isoformat(),
            "fit_cutoff": fit_cutoff.isoformat(),
            "calibration_interval": {
                "start": fit_cutoff.isoformat(),
                "end_exclusive": index[0].isoformat(),
                "regime_rows": 100,
                "rows": 100,
                "feature_missing_regime_rows": 0,
            },
            "quantile": quantiles[symbol],
            "threshold": 0.25,
            "calibration_threshold_tie_rows": 1,
            "inference_threshold_tie_rows": 1,
            "calibration_label_uses": "none",
            "inference_interval": {
                "start": index[0].isoformat(),
                "end_exclusive": end.isoformat(),
                "regime_rows": rows,
                "feature_rows": rows,
                "setup_rows": int(frames[symbol]["setup"].sum()),
            },
            "registered_scope_rows": rows,
            "registered_scope_setup_rows": int(frames[symbol]["setup"].sum()),
            "fixed_parameters": {
                "horizon_bars": 96,
                "label_available_after_bars": 97,
                "round_trip_cost_bps": 20.0,
                "train_lookback_bars": 100,
                "calibration_bars": 100,
                "inference_bars": rows,
                "step_bars": rows,
                "embargo_bars": 3,
                "minimum_train_rows": MIN_TRAIN_ROWS,
                "minimum_calibration_rows": MIN_CALIBRATION_ROWS,
                "model": "HistGradientBoostingRegressor",
                "model_parameters": dict(MODEL_PARAMETERS),
                "seed": MODEL_SEED,
                "feature_columns": list(BASE_FEATURES) + [
                    "close_ema24_gap", "ema24_ema96_gap", "range_ratio"
                ],
                "threshold_operator": "gte",
                "threshold_tie_policy": "include_all_scores_equal_to_threshold",
            },
        }
        for symbol in SYMBOLS
    )
    prepared = SimpleNamespace(
        engine_frames=frames,
        input_hashes={"short_signal_source": source_hash},
        point_in_time_status="NOT_VALIDATED",
        context_point_in_time={symbol: "NOT_VALIDATED" for symbol in SYMBOLS},
        observed_available_at={
            symbol: pd.Series(
                index + pd.Timedelta(hours=1),
                index=frames[symbol].index,
                name="available_at",
            )
            for symbol in SYMBOLS
        },
        peer_basket_returns_24={symbol: pd.Series(dtype=float) for symbol in SYMBOLS},
        relative_strength_24={symbol: pd.Series(dtype=float) for symbol in SYMBOLS},
        candidate_id=candidate_id,
        candidate_version=SHORT_REGISTERED_EXECUTION_VERSION,
        regime_id=regime,
        quantiles=quantiles,
        embargo_bars=3,
        rolling_evidence=rolling_evidence,
        engine_config=dict(SHORT_ENGINE_CONFIG),
        registration_evidence=evidence,
    )
    return plan, trial_spec, receipt, input_object, prepared


def _add_raw_control_replay(plan, inputs, tmp_path: Path):
    refs = list(plan["inputs"])
    entries = list(inputs.verified_inputs)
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
        entries.append(
            VerifiedRegisteredInput(
                json.dumps(reference, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                target,
                raw,
            )
        )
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
    return RegisteredTrialInputs(tuple(entries))


@pytest.mark.parametrize("candidate_id", IDS[1:3])
def test_short_execution_binds_full_mask_and_real_suppression_decisions(candidate_id):
    plan, trial_spec, receipt, inputs, prepared = _fixture(candidate_id)

    result = execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)

    expected_count = len(SYMBOLS) * len(prepared.engine_frames[SYMBOLS[0]])
    assert "engine_frames_snapshot_base64" not in result.to_payload()
    assert result.status == "RESEARCH_MORE"
    assert len(result.engine_result["decisions"]) == expected_count
    assert len(result.decision_trace.rows) == expected_count
    assert result.decision_trace.engine_input_hash == result.engine_result["engine_input_hash"]
    rows = {
        (row.record.symbol, row.record.bar_open): row
        for row in result.decision_trace.rows
    }
    first, second, third = prepared.engine_frames[SYMBOLS[0]].index[:3]
    selected = rows[(SYMBOLS[0], first.isoformat())]
    blocked = rows[(SYMBOLS[0], second.isoformat())]
    no_signal = rows[(SYMBOLS[0], third.isoformat())]
    assert (selected.record.decision, selected.record.reason, selected.setup) == (
        "SIGNAL", "scheduled", True
    )
    assert (blocked.record.decision, blocked.record.reason, blocked.setup) == (
        "BLOCKED", "scheduler_cooldown", True
    )
    assert (no_signal.record.decision, no_signal.record.reason, no_signal.setup) == (
        "NO_SIGNAL", "setup_false", False
    )
    assert result.prepared_inputs.point_in_time_status == "NOT_VALIDATED"
    assert result.cost_model["funding_status"] == "NOT_MODELED"
    assert result.sizing_diagnostics["status"] == "DIAGNOSTIC_ONLY"
    assert result.risk_diagnostics["status"] == "DIAGNOSTIC_ONLY"
    assert result.status != "PASS"


def test_short_execution_unknown_availability_requires_explicit_diagnostic_policy():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    prepared.observed_available_at = {
        symbol: pd.Series(
            pd.NaT,
            index=prepared.engine_frames[symbol].index,
            dtype="datetime64[ns, UTC]",
            name="available_at",
        )
        for symbol in SYMBOLS
    }

    with pytest.raises(ValueError, match="requires observed source availability"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)

    plan["input_time_policy"] = {
        "unknown_ohlcv_availability": "bar_close_assumed_diagnostic_only"
    }
    result = execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)

    assert result.status == "RESEARCH_MORE"
    assert result.prepared_inputs.point_in_time_status == "NOT_VALIDATED"
    assert result.decision_trace.availability_basis == "bar-close-assumed"
    assert all(record.available_at is None for record in result.decision_trace.records)


def test_short_execution_rejects_setup_during_model_warmup():
    plan, trial_spec, receipt, inputs, prepared = _fixture(rows=110)
    scope_start = pd.Timestamp(plan["scope"]["start"])
    first_inference = scope_start + pd.Timedelta(hours=1)
    scope_end = pd.Timestamp(plan["scope"]["end"])
    fit_cutoff = first_inference - pd.Timedelta(hours=100)
    max_available = fit_cutoff - pd.Timedelta(hours=4)
    inference_rows = len(prepared.engine_frames[SYMBOLS[0]]) - 1

    for fold in prepared.rolling_evidence:
        symbol = fold["symbol"]
        setup_rows = int(
            prepared.engine_frames[symbol].loc[
                prepared.engine_frames[symbol].index >= first_inference, "setup"
            ].sum()
        )
        fold["training_interval"] = {
            "start": (fit_cutoff - pd.Timedelta(hours=100)).isoformat(),
            "end_exclusive": fit_cutoff.isoformat(),
        }
        fold["training_max_label_available_at"] = max_available.isoformat()
        fold["training_max_label_available_at_plus_embargo"] = (
            max_available + pd.Timedelta(hours=3)
        ).isoformat()
        fold["fit_cutoff"] = fit_cutoff.isoformat()
        fold["calibration_interval"].update(
            start=fit_cutoff.isoformat(),
            end_exclusive=first_inference.isoformat(),
        )
        fold["inference_interval"].update(
            start=first_inference.isoformat(),
            end_exclusive=scope_end.isoformat(),
            regime_rows=inference_rows,
            feature_rows=inference_rows,
            setup_rows=setup_rows,
        )
        fold["registered_scope_rows"] = inference_rows
        fold["registered_scope_setup_rows"] = setup_rows
        fold["fixed_parameters"]["inference_bars"] = inference_rows
        fold["fixed_parameters"]["step_bars"] = inference_rows

    with pytest.raises(ValueError, match="prepared setup is true before first fitted inference fold"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_snapshot_is_conditional_and_roundtrips_exact_engine_frames(tmp_path):
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    inputs = _add_raw_control_replay(plan, inputs, tmp_path)

    result = execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)

    payload = result.to_payload()
    encoded = payload["engine_frames_snapshot_base64"]
    serialized = base64.b64decode(encoded, validate=True)
    from analysis.strategy_factory.registered_control_frames import (
        deserialize_engine_frames,
        hash_engine_inputs,
        serialize_engine_frames,
    )

    assert serialized == serialize_engine_frames(prepared.engine_frames)
    assert hash_engine_inputs(deserialize_engine_frames(serialized)) == result.decision_trace.engine_input_hash


@pytest.mark.parametrize("pin_problem", ["missing", "tampered", "unregistered"])
def test_short_raw_control_snapshot_fails_closed_on_serializer_pin(tmp_path, pin_problem):
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    inputs = _add_raw_control_replay(plan, inputs, tmp_path)
    if pin_problem == "missing":
        plan["raw_control_replay"].pop("frames_serializer_artifact")
    elif pin_problem == "tampered":
        plan["raw_control_replay"]["frames_serializer_artifact"]["sha256"] = "f" * 64
    else:
        plan["inputs"] = [
            item for item in plan["inputs"] if item["path"] != _RAW_CONTROL_SERIALIZER_PATH
        ]

    with pytest.raises(ValueError, match="serializer pin"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_snapshot_validator_checks_verified_bytes_hash_and_trace_mask(tmp_path):
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    inputs = _add_raw_control_replay(plan, inputs, tmp_path)
    result = execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)
    serialized = base64.b64decode(result.engine_frames_snapshot_base64, validate=True)
    from analysis.strategy_factory import registered_short_execution as execution_module
    from analysis.strategy_factory.registered_control_frames import (
        deserialize_engine_frames,
        hash_engine_inputs,
        serialize_engine_frames,
    )

    def publish(name: str, content: bytes):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {"path": name, "sha256": hashlib.sha256(content).hexdigest()}

    reference = publish("synthetic/engine_frames_snapshot.zip", serialized)
    artifacts = {"engine_frames_snapshot": reference}
    execution = {
        "engine_frames_snapshot_artifact": reference,
        "engine_input_hash": result.decision_trace.engine_input_hash,
    }
    execution_module._validate_raw_control_snapshot(
        tmp_path, plan, artifacts, execution, result.decision_trace
    )

    altered = deserialize_engine_frames(serialized)
    symbol = SYMBOLS[0]
    stamp = altered[symbol].index[0]
    current = altered[symbol].at[stamp, "setup"]
    altered[symbol].at[stamp, "setup"] = 0.0 if bool(current) else 1.0
    changed = serialize_engine_frames(altered)
    changed_ref = publish("synthetic/changed_engine_frames_snapshot.zip", changed)
    with pytest.raises(ValueError, match="setup mask disagrees"):
        execution_module._validate_raw_control_snapshot(
            tmp_path,
            plan,
            {"engine_frames_snapshot": changed_ref},
            {
                "engine_frames_snapshot_artifact": changed_ref,
                "engine_input_hash": hash_engine_inputs(altered),
            },
            result.decision_trace,
        )


def test_short_snapshot_validator_requires_conditional_artifact_reference(tmp_path):
    plan, _trial_spec, receipt, inputs, _prepared = _fixture()
    _add_raw_control_replay(plan, inputs, tmp_path)

    with pytest.raises(ValueError, match="missing execution evidence artifacts"):
        validate_registered_short_execution_artifacts(
            tmp_path,
            {"execution_artifacts": {"execution": {}, "decision_trace": {}, "ledger": {}}},
            receipt,
            plan,
        )


def test_short_h96_next_open_lifecycle_matches_raw_label_across_entry_gap():
    from analysis.strategy_factory.registered_short_signal_generator import build_h96_short_labels

    plan, trial_spec, receipt, inputs, prepared = _fixture()
    frame = prepared.engine_frames[SYMBOLS[0]]
    label, _available_at = build_h96_short_labels(frame)

    result = execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)

    assert len(result.engine_result["trades"]) == 1
    trade = result.ledger_rows[0]
    assert trade["signal_time"] == frame.index[0].isoformat()
    assert trade["entry_time"] == frame.index[1].isoformat()
    assert trade["exit_time"] == frame.index[97].isoformat()
    assert trade["entry_price"] == frame["open"].iloc[1]
    assert trade["exit_price"] == frame["open"].iloc[97]
    assert trade["net_return_bps"] == pytest.approx(label.iloc[0], abs=1e-8)
    assert trade["net_return_bps"] == pytest.approx(trade["gross_return_bps"] - 20.0)
    assert trade["bars_held"] == 96
    assert trade["side"] == "SHORT"


def test_short_bridge_rejects_prepared_frame_with_missing_clock_gap():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    symbol = SYMBOLS[0]
    prepared.engine_frames[symbol] = prepared.engine_frames[symbol].drop(
        prepared.engine_frames[symbol].index[40]
    )

    with pytest.raises(ValueError, match="does not cover the exact registered scope"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("candidate_version", "short_h96_rolling_raw_v2", "version is not supported"),
        ("candidate_id", IDS[0], "candidate ID is not one of the two current SHORT IDs"),
    ],
)
def test_short_bridge_rejects_wrong_candidate_identity(field, value, message):
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    plan[field] = value

    with pytest.raises(ValueError, match=message):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_bridge_rejects_wrong_static_execution_contract():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    trial_spec["parameters"]["execution_contract"]["round_trip_cost_bps"] = 19.0
    trial_spec["trial_config_hash"] = gov.digest(
        {"parameters": trial_spec["parameters"], "seed": trial_spec["seed"]}
    )
    plan["trial_specs"] = [trial_spec]
    receipt["parameter_hash"] = trial_spec["trial_config_hash"]

    with pytest.raises(ValueError, match="static H96 contract"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_bridge_rejects_trial_seed_not_used_by_fixed_model():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    trial_spec["seed"] = 20260902
    plan["seed"] = trial_spec["seed"]
    trial_spec["trial_config_hash"] = gov.digest(
        {"parameters": trial_spec["parameters"], "seed": trial_spec["seed"]}
    )
    receipt["parameter_hash"] = trial_spec["trial_config_hash"]

    with pytest.raises(ValueError, match="fixed raw-model seed"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_bridge_rejects_missing_runtime_code_snapshot():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    omitted = "analysis/strategy_factory/registered_short_input_adapter.py"
    plan["inputs"] = [item for item in plan["inputs"] if item["path"] != omitted]

    with pytest.raises(ValueError, match="runtime source is not uniquely registered"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_bridge_rejects_drifted_captured_generator_snapshot():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    target = "analysis/strategy_factory/registered_short_signal_generator.py"
    changed = []
    for entry in inputs.verified_inputs:
        if entry.reference["path"] == target:
            entry = replace(entry, verified_bytes=entry.verified_bytes + b"\n# drift")
        changed.append(entry)
    drifted = RegisteredTrialInputs(tuple(changed))

    with pytest.raises(ValueError, match="runtime source drifted"):
        execute_registered_short_trial(plan, trial_spec, receipt, drifted, prepared)


def test_short_identity_roles_bind_signal_generator_and_shared_execution_engine():
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    plan["executable_source_artifacts"]["signal"]["path"] = (
        "analysis/strategy_factory/three_reference_strategy_backtrader.py"
    )

    with pytest.raises(ValueError, match="signal source differs from StrategyIdentity"):
        execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)


def test_short_isolated_entry_stages_captured_code_and_prepares_in_child(monkeypatch):
    plan, trial_spec, receipt, inputs, _prepared = _fixture()
    import analysis.strategy_factory.registered_short_execution as execution_module

    def fake_subprocess_run(args, *, cwd, env, capture_output, text, check):
        source_root = Path(cwd)
        request = json.loads((source_root / "trial_request.json").read_text(encoding="utf-8"))
        assert request["plan"] == plan
        assert "verify_registered_inputs" in args[2]
        assert "prepare_registered_short_inputs" in args[2]
        assert "execute_registered_short_trial" in args[2]
        signal_path = source_root / _IDENTITY_SOURCE_PATHS["signal"]
        assert hashlib.sha256(signal_path.read_bytes()).hexdigest() == plan[
            "strategy_identity"
        ]["executable_sources"]["signal"]
        (source_root / "trial_output.json").write_text(
            json.dumps({"status": "RESEARCH_MORE", "reason": "synthetic child result"}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(execution_module.subprocess, "run", fake_subprocess_run)
    output = execute_registered_short_trial_isolated(
        plan, trial_spec, receipt, inputs, project_root=ROOT
    )

    assert output["status"] == "RESEARCH_MORE"


def test_short_artifact_validator_rejects_pass_and_accepts_complete_nonacceptance(tmp_path):
    plan, trial_spec, receipt, inputs, prepared = _fixture()
    execution = execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)
    from analysis.pipeline_contracts import StrategyIdentity

    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    common = {
        "experiment_id": plan["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": identity.candidate_id,
        "candidate_version": identity.candidate_version,
        "strategy_identity_hash": identity.identity_hash,
    }
    payload = execution.to_payload()

    def publish(relative: str, value: dict):
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}

    trace_ref = publish("synthetic/decision_trace.json", payload["decision_trace"])
    ledger = {
        "artifact_kind": "registered_short_trade_ledger",
        "schema_version": "registered_short_trade_ledger_v1",
        **common,
        "rows": payload["ledger_rows"],
    }
    ledger["ledger_hash"] = gov.digest(ledger)
    ledger_ref = publish("synthetic/ledger.json", ledger)
    trace = payload["decision_trace"]
    engine = payload["engine_result"]
    execution_artifact = {
        "artifact_kind": "registered_short_execution",
        "schema_version": SHORT_REGISTERED_EXECUTION_VERSION,
        **common,
        "execution_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "execution_contract": dict(SHORT_EXECUTION_CONTRACT),
        "input_artifacts": sorted(
            ({"path": ref["path"], "sha256": ref["sha256"]} for ref in plan["inputs"]),
            key=lambda item: (item["path"], item["sha256"]),
        ),
        "engine_input_hash": trace["engine_input_hash"],
        "decision_count": len(trace["rows"]),
        "trade_count": len(payload["ledger_rows"]),
        "point_in_time_status": payload["point_in_time_status"],
        "context_point_in_time": payload["context_point_in_time"],
        "availability_basis": trace["rows"][0]["availability_basis"],
        "decision_trace_hash": trace["trace_hash"],
        "decision_trace_artifact": trace_ref,
        "ledger_artifact": ledger_ref,
        "cost_model": payload["cost_model"],
        "sizing_diagnostics": payload["sizing_diagnostics"],
        "risk_diagnostics": payload["risk_diagnostics"],
        "registration_evidence": payload["registration_evidence"],
        "rolling_evidence": payload["rolling_evidence"],
        "rolling_evidence_hash": gov.digest(payload["rolling_evidence"]),
        "engine_decisions": engine["decisions"],
        "engine_trades": engine["trades"],
    }
    execution_artifact["execution_hash"] = gov.digest(execution_artifact)
    execution_ref = publish("synthetic/execution.json", execution_artifact)
    result = {
        "status": "RESEARCH_MORE",
        "train_score": None,
        "execution_artifacts": {
            "execution": execution_ref,
            "decision_trace": trace_ref,
            "ledger": ledger_ref,
        },
    }

    _materialize_registered_quantile_source(tmp_path, inputs)
    validate_registered_short_execution_artifacts(tmp_path, result, receipt, plan)
    result.update(
        train_score=12.5,
        score_window="train_only",
        train_observations_artifact={
            "path": "synthetic/train_observations.json",
            "sha256": "a" * 64,
        },
    )
    validate_registered_short_execution_artifacts(tmp_path, result, receipt, plan)
    with pytest.raises(ValueError, match="train-only observation artifact"):
        validate_registered_short_execution_artifacts(
            tmp_path,
            {**result, "train_observations_artifact": None},
            receipt,
            plan,
        )
    result.pop("train_score")
    result.pop("score_window")
    result.pop("train_observations_artifact")

    wrong_seed_plan = json.loads(json.dumps(plan))
    wrong_seed_plan["seed"] = 20260902
    wrong_seed_plan["trial_specs"][0]["seed"] = 20260902
    wrong_seed_plan["trial_specs"][0]["trial_config_hash"] = gov.digest(
        {
            "parameters": wrong_seed_plan["trial_specs"][0]["parameters"],
            "seed": wrong_seed_plan["trial_specs"][0]["seed"],
        }
    )
    with pytest.raises(ValueError, match="artifact plan/trial seed must equal"):
        validate_registered_short_execution_artifacts(
            tmp_path, result, receipt, wrong_seed_plan
        )

    def validate_variant(name: str, variant: dict, message: str):
        variant.pop("execution_hash", None)
        variant["execution_hash"] = gov.digest(variant)
        variant_ref = publish(f"synthetic/{name}.json", variant)
        variant_result = json.loads(json.dumps(result))
        variant_result["execution_artifacts"]["execution"] = variant_ref
        with pytest.raises(ValueError, match=message):
            validate_registered_short_execution_artifacts(
                tmp_path, variant_result, receipt, plan
            )

    warmup_setup = json.loads(json.dumps(execution_artifact))
    scope_start = pd.Timestamp(plan["scope"]["start"])
    first_inference = scope_start + pd.Timedelta(hours=1)
    scope_end = pd.Timestamp(plan["scope"]["end"])
    fit_cutoff = first_inference - pd.Timedelta(hours=100)
    max_available = fit_cutoff - pd.Timedelta(hours=4)
    for fold in warmup_setup["rolling_evidence"]:
        symbol = fold["symbol"]
        setup_rows = sum(
            bool(row["setup"])
            for row in trace["rows"]
            if row["record"]["symbol"] == symbol
            and pd.Timestamp(row["record"]["bar_open"]) >= first_inference
        )
        fold["training_interval"] = {
            "start": (fit_cutoff - pd.Timedelta(hours=100)).isoformat(),
            "end_exclusive": fit_cutoff.isoformat(),
        }
        fold["training_max_label_available_at"] = max_available.isoformat()
        fold["training_max_label_available_at_plus_embargo"] = (
            max_available + pd.Timedelta(hours=3)
        ).isoformat()
        fold["fit_cutoff"] = fit_cutoff.isoformat()
        fold["calibration_interval"].update(
            start=fit_cutoff.isoformat(),
            end_exclusive=first_inference.isoformat(),
        )
        fold["inference_interval"].update(
            start=first_inference.isoformat(),
            end_exclusive=scope_end.isoformat(),
            regime_rows=len(trace["rows"]) // len(SYMBOLS) - 1,
            feature_rows=len(trace["rows"]) // len(SYMBOLS) - 1,
            setup_rows=setup_rows,
        )
        fold["registered_scope_rows"] = len(trace["rows"]) // len(SYMBOLS) - 1
        fold["registered_scope_setup_rows"] = setup_rows
        fold["fixed_parameters"]["inference_bars"] = len(trace["rows"]) // len(SYMBOLS) - 1
        fold["fixed_parameters"]["step_bars"] = len(trace["rows"]) // len(SYMBOLS) - 1
    warmup_setup["rolling_evidence_hash"] = gov.digest(warmup_setup["rolling_evidence"])
    validate_variant(
        "execution_warmup_setup",
        warmup_setup,
        "trace contains setup before first fitted inference fold",
    )

    missing_evidence = json.loads(json.dumps(execution_artifact))
    missing_evidence.pop("rolling_evidence")
    missing_evidence.pop("rolling_evidence_hash")
    validate_variant("execution_missing_folds", missing_evidence, "malformed rolling evidence")

    tampered_evidence = json.loads(json.dumps(execution_artifact))
    tampered_evidence["rolling_evidence"][0]["registered_scope_setup_rows"] += 1
    tampered_evidence["rolling_evidence_hash"] = gov.digest(
        tampered_evidence["rolling_evidence"]
    )
    validate_variant(
        "execution_tampered_folds",
        tampered_evidence,
        "setup counts disagree with the bound decision trace",
    )

    tampered_inference_count = json.loads(json.dumps(execution_artifact))
    btc_fold = next(
        item for item in tampered_inference_count["rolling_evidence"]
        if item["symbol"] == SYMBOLS[0]
    )
    btc_fold["inference_interval"]["setup_rows"] = 0
    tampered_inference_count["rolling_evidence_hash"] = gov.digest(
        tampered_inference_count["rolling_evidence"]
    )
    validate_variant(
        "execution_tampered_inference_count",
        tampered_inference_count,
        "setup counts disagree with the bound decision trace",
    )

    tampered_quantiles = json.loads(json.dumps(execution_artifact))
    tampered_quantiles["registration_evidence"]["quantiles"][SYMBOLS[0]] += 0.01
    for fold in tampered_quantiles["rolling_evidence"]:
        if fold["symbol"] == SYMBOLS[0]:
            fold["quantile"] = tampered_quantiles["registration_evidence"]["quantiles"][SYMBOLS[0]]
    tampered_quantiles["rolling_evidence_hash"] = gov.digest(
        tampered_quantiles["rolling_evidence"]
    )
    validate_variant(
        "execution_tampered_quantiles",
        tampered_quantiles,
        "quantiles disagree with the hash-verified source",
    )

    result["status"] = "PASS"
    with pytest.raises(ValueError, match="cannot imply PASS"):
        validate_registered_short_execution_artifacts(tmp_path, result, receipt, plan)


def test_short_trial_runner_publishes_validator_accepted_trace_ledger_and_execution(tmp_path):
    from analysis.strategy_factory.registered_trial_runner import (
        _STATIC_ADAPTERS,
        _publish_short_execution_artifacts,
    )

    plan, trial_spec, receipt, inputs, prepared = _fixture()
    prepared.rolling_evidence = _extend_evidence_one_bar_around_scope(
        prepared.rolling_evidence,
        scope_start=pd.Timestamp(plan["scope"]["start"]),
        scope_end=pd.Timestamp(plan["scope"]["end"]),
    )
    execution = execute_registered_short_trial(
        plan, trial_spec, receipt, inputs, prepared
    ).to_payload()
    registration = {"plan": plan}
    references = _publish_short_execution_artifacts(
        tmp_path,
        registration,
        receipt,
        execution,
        execution_started_at="2025-01-01T00:00:00Z",
    )
    result = {
        "status": "RESEARCH_MORE",
        "train_score": None,
        "execution_artifacts": references,
    }

    _materialize_registered_quantile_source(tmp_path, inputs)
    assert _STATIC_ADAPTERS[(IDS[1], SHORT_REGISTERED_EXECUTION_VERSION)]
    assert _STATIC_ADAPTERS[(IDS[2], SHORT_REGISTERED_EXECUTION_VERSION)]
    execution_artifact = gov._read_verified_json(tmp_path, references["execution"])
    assert execution_artifact["rolling_evidence"]
    assert execution_artifact["rolling_evidence_hash"] == gov.digest(
        execution_artifact["rolling_evidence"]
    )
    execution_validation_result = dict(result)
    execution_validation_result["execution_artifacts"] = {
        key: value
        for key, value in result["execution_artifacts"].items()
        if key != "portfolio_diagnostic"
    }
    validate_registered_short_execution_artifacts(
        tmp_path, execution_validation_result, receipt, plan
    )
