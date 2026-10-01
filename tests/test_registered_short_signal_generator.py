from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analysis.strategy_factory.registered_short_signal_generator as short_generator
from analysis.strategy_factory.registered_short_signal_generator import (
    HORIZON_BARS,
    LABEL_AVAILABILITY_BARS,
    REQUIRED_COLUMNS,
    ROUND_TRIP_COST_BPS,
    build_h96_short_labels,
    generate_registered_short_signals,
)
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES


def _frame(rows: int = 350) -> pd.DataFrame:
    rng = np.random.default_rng(240926)
    index = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    returns = rng.normal(0.0001, 0.002, rows)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close,
            "volume": rng.lognormal(5.0, 0.25, rows),
            "ema24": pd.Series(close).ewm(span=24, adjust=False).mean().to_numpy(),
            "ema96": pd.Series(close).ewm(span=96, adjust=False).mean().to_numpy(),
            "regime_id": "SIDEWAYS_LOWVOL",
        },
        index=index,
    )
    for column in BASE_FEATURES:
        frame[column] = rng.normal(0.0, 1.0, rows)
    frame["range"] = rng.uniform(0.001, 0.02, rows)
    frame["range20_mean"] = rng.uniform(0.001, 0.02, rows)
    return frame


def _generate(frame: pd.DataFrame, **overrides):
    config = {
        "regime_id": "SIDEWAYS_LOWVOL",
        "quantiles": {"BTC": 0.70},
        "embargo_bars": 0,
        "train_lookback_bars": 200,
        "calibration_bars": 50,
        "inference_bars": 50,
        "step_bars": 50,
    }
    config.update(overrides)
    return generate_registered_short_signals({"BTC": frame}, **config)


def test_h96_label_uses_next_open_and_records_fill_availability():
    index = pd.date_range("2025-01-01", periods=140, freq="h", tz="UTC")
    frame = pd.DataFrame({"open": np.arange(100.0, 240.0)}, index=index)

    labels, available_at = build_h96_short_labels(frame)

    entry = float(frame["open"].iloc[11])
    exit_price = float(frame["open"].iloc[10 + LABEL_AVAILABILITY_BARS])
    assert HORIZON_BARS == 96
    assert labels.iloc[10] == pytest.approx((entry - exit_price) / entry * 10_000 - 20.0)
    assert available_at.iloc[10] == index[10] + pd.Timedelta(97, unit="h")
    assert labels.iloc[-97:].isna().all()


def test_h96_label_matches_short_backtrader_next_open_fill_across_a_gap():
    index = pd.date_range("2025-01-01", periods=110, freq="h", tz="UTC")
    open_ = np.full(len(index), 100.0)
    close = np.full(len(index), 100.0)
    close[96] = 90.0
    open_[97] = 110.0
    close[97] = 110.0
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + 1.0,
            "low": np.minimum(open_, close) - 1.0,
            "close": close,
            "volume": 100.0,
            "setup": False,
            "oi6": 0.0,
            "shock": 0.0,
        },
        index=index,
    )
    frame.loc[index[0], "setup"] = True

    labels, _ = build_h96_short_labels(frame)
    execution = run_engine(
        {"BTC": frame}, side="SHORT", horizon=96, delay=0,
        exit_mode="next_open", cost_bps=ROUND_TRIP_COST_BPS,
    )

    trade = execution["trades"][0]
    assert trade["entry_price"] == open_[1]
    assert trade["exit_price"] == open_[97]
    assert trade["exit_price"] != close[96]
    assert trade["net_return_bps"] == pytest.approx(labels.iloc[0])


def test_rolling_signals_are_deterministic_purged_and_only_in_inference_windows():
    frame = _frame()

    first, evidence = _generate(frame)
    second, repeated_evidence = _generate(frame.copy())

    assert first["BTC"]["setup"].equals(second["BTC"]["setup"])
    assert evidence == repeated_evidence
    assert len(evidence) == 2
    assert all(item["training_rows"] >= 40 for item in evidence)
    assert all(
        pd.Timestamp(item["training_max_label_available_at"])
        < pd.Timestamp(item["fit_cutoff"])
        for item in evidence
    )
    assert all(item["calibration_label_uses"] == "none" for item in evidence)
    active = first["BTC"]["setup"]
    assert not active.loc[frame.index < frame.index[250]].any()
    assert active.dtype == bool


@pytest.mark.parametrize("rows", [300, 350])
def test_final_fold_accepts_exact_scope_end_and_records_exclusive_endpoint(rows: int):
    frame = _frame(rows=rows)

    _, evidence = _generate(frame)

    assert pd.Timestamp(evidence[-1]["inference_interval"]["end_exclusive"]) == (
        frame.index[-1] + pd.Timedelta(1, unit="h")
    )


def test_rejects_trailing_partial_inference_window_instead_of_marking_it_no_signal():
    with pytest.raises(ValueError, match="leaves trailing bars unscored"):
        _generate(_frame(rows=351))


def test_registered_prefix_policy_scores_tail_without_changing_prior_decisions():
    frame = _frame(rows=351)
    complete, _ = _generate(frame.iloc[:350])
    prefix, evidence = _generate(frame, final_inference_policy="score_observed_prefix")
    assert prefix["BTC"]["setup"].iloc[:350].equals(complete["BTC"]["setup"])
    last = evidence[-1]["inference_interval"]
    assert last["partial"] is True
    assert last["observed_rows"] == 1
    assert pd.Timestamp(last["observed_end_exclusive"]) == frame.index[-1] + pd.Timedelta(hours=1)
    assert pd.Timestamp(last["end_exclusive"]) > pd.Timestamp(last["observed_end_exclusive"])
    assert last["feature_rows"] == 1
    assert pd.Timestamp(evidence[-1]["training_max_label_available_at_plus_embargo"]) < pd.Timestamp(evidence[-1]["fit_cutoff"])


def test_registered_prefix_policy_never_uses_future_in_same_forecast_window():
    frame = _frame(rows=387)
    short, _ = _generate(frame.iloc[:351], final_inference_policy="score_observed_prefix")
    long, _ = _generate(frame, final_inference_policy="score_observed_prefix")
    assert short["BTC"]["setup"].equals(long["BTC"]["setup"].iloc[:351])


def test_empty_regime_inference_window_is_a_valid_zero_signal_fold():
    frame = _frame(rows=300)
    frame.loc[frame.index[250]:, "regime_id"] = "OTHER"

    outputs, evidence = _generate(frame)

    assert not outputs["BTC"].loc[frame.index[250]:, "setup"].any()
    assert evidence[0]["inference_interval"]["regime_rows"] == 0
    assert evidence[0]["inference_interval"]["setup_rows"] == 0


def test_target_regime_inference_with_missing_feature_is_explicitly_unavailable():
    frame = _frame(rows=300)
    frame.loc[frame.index[275], BASE_FEATURES[0]] = np.nan

    outputs, evidence = _generate(frame)

    assert not outputs["BTC"].loc[frame.index[275], "setup"]
    assert not outputs["BTC"].loc[frame.index[275], "context_available"]
    assert evidence[0]["inference_interval"]["regime_rows"] == 50
    assert evidence[0]["inference_interval"]["feature_rows"] == 49
    assert evidence[0]["inference_interval"]["feature_unavailable_rows"] == 1


def test_explicitly_unavailable_context_is_excluded_and_blocks_inference():
    frame = _frame(rows=300)
    frame["context_available"] = True
    frame.loc[frame.index[275], "context_available"] = False

    outputs, evidence = _generate(frame)

    assert not outputs["BTC"].loc[frame.index[275], "setup"]
    assert not outputs["BTC"].loc[frame.index[275], "context_available"]
    assert evidence[0]["inference_interval"]["feature_unavailable_rows"] == 1


def test_missing_calibration_feature_is_excluded_and_reported():
    frame = _frame(rows=300)
    frame.loc[frame.index[205], BASE_FEATURES[0]] = np.nan

    _, evidence = _generate(frame)

    assert evidence[0]["calibration_interval"]["regime_rows"] == 50
    assert evidence[0]["calibration_interval"]["rows"] == 49
    assert evidence[0]["calibration_interval"]["feature_missing_regime_rows"] == 1


def test_threshold_ties_are_explicit_and_counted(monkeypatch):
    class ConstantModel:
        def __init__(self, **_parameters):
            pass

        def fit(self, _features, _labels):
            return self

        def predict(self, features):
            return np.zeros(len(features), dtype=float)

    monkeypatch.setattr(short_generator, "HistGradientBoostingRegressor", ConstantModel)
    frame = _frame()

    outputs, evidence = _generate(frame)

    assert outputs["BTC"].loc[frame.index[250:300], "setup"].all()
    assert evidence[0]["threshold"] == 0.0
    assert evidence[0]["calibration_threshold_tie_rows"] == 50
    assert evidence[0]["inference_threshold_tie_rows"] == 50
    assert evidence[0]["fixed_parameters"]["threshold_operator"] == "gte"
    assert evidence[0]["fixed_parameters"]["threshold_tie_policy"] == (
        "include_all_scores_equal_to_threshold"
    )


def test_future_rows_cannot_change_an_already_emitted_inference_prefix():
    frame = _frame()
    baseline, baseline_evidence = _generate(frame)
    changed = frame.copy()
    future_start = 280
    for column in REQUIRED_COLUMNS:
        if column == "regime_id":
            continue
        changed.loc[changed.index[future_start]:, column] = (
            changed.loc[changed.index[future_start]:, column].astype(float) + 25.0
        )

    replay, replay_evidence = _generate(changed)

    prefix = frame.index[250:future_start]
    assert baseline["BTC"].loc[prefix, "setup"].equals(replay["BTC"].loc[prefix, "setup"])
    for key in (
        "training_rows",
        "training_interval",
        "training_max_label_available_at",
        "fit_cutoff",
        "calibration_interval",
        "quantile",
        "threshold",
    ):
        assert baseline_evidence[0][key] == replay_evidence[0][key]


@pytest.mark.parametrize("step", [40, 60])
def test_rejects_overlapping_or_gapped_inference_schedule(step: int):
    with pytest.raises(ValueError, match="step_bars must equal inference_bars"):
        _generate(_frame(), step_bars=step)


def test_rejects_non_string_symbol_before_sorting_mapping_keys():
    frame = _frame()
    with pytest.raises(ValueError, match="symbols must be non-empty strings"):
        generate_registered_short_signals(
            {1: frame, "BTC": frame},
            regime_id="SIDEWAYS_LOWVOL",
            quantiles={"BTC": 0.70},
            embargo_bars=0,
        )


def test_rejects_gapped_or_non_utc_feature_clocks():
    gapped = _frame()
    gapped = gapped.drop(index=gapped.index[100])
    with pytest.raises(ValueError, match="complete hourly clock"):
        _generate(gapped)

    non_utc = _frame()
    non_utc.index = non_utc.index.tz_convert("Europe/Istanbul")
    with pytest.raises(ValueError, match="UTC timezone"):
        _generate(non_utc)


def test_rejects_misaligned_symbols_and_invalid_quantiles():
    btc = _frame()
    eth = _frame()
    eth.index = eth.index + pd.Timedelta(1, unit="h")
    with pytest.raises(ValueError, match="exactly aligned UTC indexes"):
        generate_registered_short_signals(
            {"BTC": btc, "ETH": eth},
            regime_id="SIDEWAYS_LOWVOL",
            quantiles={"BTC": 0.7, "ETH": 0.7},
            embargo_bars=0,
        )

    with pytest.raises(ValueError, match="quantile must be finite"):
        _generate(_frame(), quantiles={"BTC": 1.0})

    with pytest.raises(ValueError, match="embargo_bars must be a non-negative"):
        _generate(_frame(), embargo_bars=-1)


def test_embargo_is_applied_after_outcome_availability_and_recorded():
    _, no_embargo = _generate(_frame(), embargo_bars=0)
    _, with_embargo = _generate(_frame(), embargo_bars=10)

    assert with_embargo[0]["training_rows"] < no_embargo[0]["training_rows"]
    assert with_embargo[0]["fixed_parameters"]["embargo_bars"] == 10
    assert pd.Timestamp(with_embargo[0]["training_max_label_available_at_plus_embargo"]) < pd.Timestamp(
        with_embargo[0]["fit_cutoff"]
    )


def test_rejects_missing_features_and_incomplete_or_empty_train_folds():
    missing = _frame().drop(columns=[BASE_FEATURES[0]])
    with pytest.raises(ValueError, match="missing required columns"):
        _generate(missing)

    with pytest.raises(ValueError, match="no complete rolling"):
        _generate(_frame(rows=250))

    no_training_regime = _frame()
    no_training_regime["regime_id"] = "OTHER"
    with pytest.raises(ValueError, match="insufficient purged training rows"):
        _generate(no_training_regime)
