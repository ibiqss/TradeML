import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import short_69k_independent_signal_validation as validator


def _feature_frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-15 09:00:00Z", periods=3, freq="h")
    values = {name: np.ones(3, dtype=float) for name in validator.BASE_FEATURES}
    values.update({"close": [100.0, 101.0, 102.0], "ema24": [100.0, 100.0, 100.0], "ema96": [100.0, 100.0, 100.0]})
    frame = pd.DataFrame(values, index=index)
    frame.attrs["_contract_regime_table"] = pd.DataFrame({"regime_id": ["TRANSITION"] * 3}, index=index)
    return frame


def _metadata() -> dict:
    return {
        "feature_schema_hash": validator.FEATURE_SCHEMA_HASH,
        "feature_columns": list(validator.FEATURE_COLUMNS),
        "training_medians": {},
        "threshold": 150.0,
    }


class _Scores:
    def predict(self, values):
        assert list(values.columns) == list(validator.FEATURE_COLUMNS)
        return np.array([200.0, 100.0, 300.0])


def test_direct_model_and_regime_gate_are_raw_frame_only():
    mask, scores = validator._predict_mask(_feature_frame(), _Scores(), _metadata(), "TRANSITION")

    assert mask.tolist() == [True, False, True]
    assert scores.tolist() == [200.0, 100.0, 300.0]


def test_feature_metadata_drift_fails_before_model_call():
    metadata = _metadata()
    metadata["feature_columns"] = ["wrong_column"]

    with pytest.raises(ValueError, match="feature metadata mismatch"):
        validator._predict_mask(pd.DataFrame(), _Scores(), metadata, "TRANSITION")


def test_comparison_ledger_is_blocked_during_raw_generation(tmp_path):
    comparison = tmp_path / "comparison.parquet"
    comparison.write_bytes(b"not a parquet file")

    with validator._deny_comparison_reads((comparison,)):
        with pytest.raises(RuntimeError, match="comparison ledger"):
            pd.read_parquet(comparison)


def test_outside_root_metadata_is_rejected_before_joblib_load(tmp_path, monkeypatch):
    import joblib

    project_root = tmp_path / "project"
    bundle_root = project_root / "bundle"
    bundle_root.mkdir(parents=True)
    outside_model = tmp_path / "outside_model.joblib"
    outside_model.write_bytes(b"outside model bytes")
    outside_metadata = tmp_path / "outside_metadata.json"
    metadata = {
        "candidate_id": "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        "symbol": "BTC",
        "feature_schema_hash": validator.FEATURE_SCHEMA_HASH,
        "feature_columns": list(validator.FEATURE_COLUMNS),
        "model_purpose": "production",
        "live_execution_enabled": False,
        "threshold": 0.0,
        "model_artifact": {
            "path": outside_model.name,
            "sha256": hashlib.sha256(outside_model.read_bytes()).hexdigest(),
        },
    }
    outside_metadata.write_text(json.dumps(metadata), encoding="utf-8")
    bundle = {
        "candidate_id": "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        "side": "SHORT",
        "timeframe": "1h",
        "strategy_parameters": {
            "feature_schema_hash": validator.FEATURE_SCHEMA_HASH,
            "model_artifacts": {
                "BTC": {
                    "path": str(outside_metadata),
                    "sha256": hashlib.sha256(outside_metadata.read_bytes()).hexdigest(),
                },
            },
        },
        "execution_profile": {"horizon_bars": validator.HORIZON},
    }
    monkeypatch.setattr(validator, "ROOT", project_root.resolve())
    monkeypatch.setattr(validator, "SYMBOLS", ("BTC",))
    load_calls = []

    def guarded_load(path):
        load_calls.append(path)
        raise AssertionError("joblib.load must not receive outside-root metadata")

    monkeypatch.setattr(joblib, "load", guarded_load)
    with pytest.raises(ValueError, match="absolute|outside|model metadata"):
        validator._load_model_set(
            bundle_root,
            "SHORT_CAUSAL_RANKER_TRANSITION_H96",
            "production",
            declared_bundle=bundle,
        )

    assert load_calls == []


def test_event_comparator_passes_exact_times_and_rejects_latency_drift():
    identity = {
        "candidate_id": "SHORT_CAUSAL_RANKER_TRANSITION_H96",
        "candidate_version": validator.RUNTIME_VERSION,
        "regime": "TRANSITION",
        "timeframe": "1h",
        "side": "SHORT",
        "scenario_id": validator.SCENARIO_ID,
        "engine": validator.ENGINE,
    }
    source = pd.DataFrame(
        [{
            **identity,
            "symbol": "BTC",
            "signal_time": "2026-01-15T09:00:00+00:00",
            "entry_time": "2026-01-15T10:00:00+00:00",
            "outcome_available_at": "2026-01-19T10:00:00+00:00",
            "entry_price": 100.0,
            "exit_price": 90.0,
            "trade_id": "BTC__2026-01-15T09:00:00+00:00",
        }]
    )
    generated = source.copy()
    assert validator.compare_events(source, generated, expected_identity=identity)["status"] == "PASS"
    assert validator.compare_events(source, generated, expected_identity=identity)["entry_delay_bars"]["status"] == "PASS"

    altered = generated.copy()
    altered.loc[0, "entry_time"] = "2026-01-15T11:00:00+00:00"
    result = validator.compare_events(source, altered, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["entry_delay_bars"]["status"] == "FAIL"

    same_wrong_clock = source.copy()
    same_wrong_clock.loc[0, "entry_time"] = "2026-01-15T11:00:00+00:00"
    same_wrong_clock.loc[0, "outcome_available_at"] = "2026-01-19T11:00:00+00:00"
    result = validator.compare_events(same_wrong_clock, same_wrong_clock, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["entry_delay_bars"]["status"] == "FAIL"

    wrong_horizon = source.copy()
    wrong_horizon.loc[0, "outcome_available_at"] = "2026-01-19T11:01:00+00:00"
    result = validator.compare_events(source, wrong_horizon, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["holding_bars"]["status"] == "FAIL"

    wrong_price = source.copy()
    wrong_price.loc[0, "exit_price"] = 91.0
    result = validator.compare_events(source, wrong_price, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert any(item["field"] == "exit_price" for item in result["mismatches"])

    same_wrong_subhour_clock = source.copy()
    same_wrong_subhour_clock.loc[0, "entry_time"] = "2026-01-15T10:20:00+00:00"
    same_wrong_subhour_clock.loc[0, "outcome_available_at"] = "2026-01-19T10:40:00+00:00"
    result = validator.compare_events(same_wrong_subhour_clock, same_wrong_subhour_clock, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["entry_delay_bars"]["status"] == "FAIL"
    assert result["holding_bars"]["status"] == "FAIL"

    wrong_identity = source.copy()
    wrong_identity["candidate_id"] = "WRONG_CANDIDATE"
    result = validator.compare_events(wrong_identity, wrong_identity, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["identity"]["status"] == "FAIL"

    missing_source_identity = source.copy()
    missing_source_identity.loc[0, "candidate_id"] = None
    result = validator.compare_events(missing_source_identity, source, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["identity"]["status"] == "FAIL"

    missing_generated_identity = source.copy()
    missing_generated_identity.loc[0, "candidate_id"] = None
    result = validator.compare_events(source, missing_generated_identity, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["identity"]["status"] == "FAIL"

    duplicate_btc = source.copy()
    duplicate_eth = source.copy()
    duplicate_eth["symbol"] = "ETH"
    source_with_duplicates = pd.concat([source, duplicate_btc, duplicate_eth], ignore_index=True)
    generated_with_duplicates = pd.concat([source, duplicate_eth, duplicate_eth], ignore_index=True)
    result = validator.compare_events(source_with_duplicates, generated_with_duplicates, expected_identity=identity)
    assert result["status"] == "FAIL"
    assert result["duplicate_keys"]["status"] == "FAIL"


def test_full_signal_mask_comparison_sees_non_event_mask_differences():
    frames = {symbol: _feature_frame() for symbol in validator.SYMBOLS}
    expected = {symbol: pd.Series(False, index=frames[symbol].index) for symbol in validator.SYMBOLS}
    actual = {symbol: values.copy() for symbol, values in expected.items()}
    actual["BTC"].iloc[1] = True

    result = validator.compare_signal_masks(
        expected,
        actual,
        frames,
        start=validator.SPLIT,
        end=validator.END,
    )

    assert result["status"] == "FAIL"
    assert result["mismatch_count"] == 1
    assert result["by_symbol"]["BTC"]["actual"]["true_count"] == 1


def test_short_metrics_use_disjoint_evaluation_and_holdout_windows():
    holdout_start = validator.END - validator.timedelta(days=54)
    source = pd.DataFrame([
        {"signal_time": validator.SPLIT, "outcome_available_at": validator.SPLIT, "net_return_bps": 1.0},
        {"signal_time": holdout_start + validator.timedelta(hours=1), "outcome_available_at": holdout_start + validator.timedelta(hours=1), "net_return_bps": 2.0},
    ])

    result = validator._source_metrics(source)

    assert result["evaluation"]["trade_count"] == 1
    assert result["holdout"]["trade_count"] == 1
    assert result["recent_120d"]["trade_count"] == 0


def test_short_metrics_purge_outcomes_crossing_each_window_boundary():
    hour = validator.timedelta(hours=1)
    holdout_start = validator.END - validator.timedelta(days=54)
    recent_start = holdout_start - validator.timedelta(days=120)
    source = pd.DataFrame([
        # Equality at a window end is available by that boundary and remains eligible.
        {"signal_time": validator.START, "outcome_available_at": validator.SPLIT, "net_return_bps": 1.0},
        {"signal_time": validator.SPLIT, "outcome_available_at": validator.SPLIT, "net_return_bps": 2.0},
        {"signal_time": holdout_start, "outcome_available_at": validator.END, "net_return_bps": 3.0},
        {"signal_time": recent_start, "outcome_available_at": holdout_start, "net_return_bps": 4.0},
        # An outcome after each cohort's end purges that trade from the cohort.
        {"signal_time": validator.START + hour, "outcome_available_at": validator.SPLIT + hour, "net_return_bps": 10.0},
        {"signal_time": holdout_start - hour, "outcome_available_at": holdout_start + hour, "net_return_bps": 20.0},
        {"signal_time": validator.END - hour, "outcome_available_at": validator.END + hour, "net_return_bps": 30.0},
        {"signal_time": recent_start + hour, "outcome_available_at": holdout_start + hour, "net_return_bps": 40.0},
    ])

    result = validator._source_metrics(source)

    assert result["train_diagnostic"]["trade_count"] == 1
    assert result["evaluation"]["trade_count"] == 2
    assert result["holdout"]["trade_count"] == 1
    assert result["recent_120d"]["trade_count"] == 1


def test_validator_does_not_import_live_signal_or_frozen_model_helper():
    source = Path(validator.__file__).read_text(encoding="utf-8")

    assert "from live_trading.strategies.three_reference" not in source
    assert "from live_trading.core.frozen_model" not in source
    assert "predict_frozen" not in source


def test_short_registration_dependency_closure_includes_context_and_model_chains():
    dependencies = validator._required_registration_dependencies(
        "SHORT_CAUSAL_RANKER_TRANSITION_H96"
    )

    assert "data/microstructure/BTCUSDT_aggtrades_1h.parquet" in dependencies
    assert "data/futures_context/BTCUSDT_metrics_5m.parquet" in dependencies
    assert "data/futures_context/BTCUSDT_open_interest_1h.parquet" in dependencies
    assert "analysis/strategy_factory/contextual_regime_research.py" in dependencies
    assert any(path.endswith("/BTC_historical_replay.json") for path in dependencies)
    assert any(path.endswith("/BTC_historical_replay.joblib") for path in dependencies)
    assert any(path.endswith("/BTC_production.json") for path in dependencies)
    assert any(path.endswith("/BTC_production.joblib") for path in dependencies)
