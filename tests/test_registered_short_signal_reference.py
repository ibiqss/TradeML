from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.registered_short_signal_generator import (
    generate_registered_short_signals,
)
from analysis.strategy_factory.registered_short_signal_reference import (
    CALIBRATION_BARS,
    INFERENCE_BARS,
    LABEL_AVAILABLE_AFTER_BARS,
    TRAIN_LOOKBACK_BARS,
    _eligible_training_positions,
    _independent_h96_labels,
    generate_reference_short_signal_masks,
)


SYMBOLS = ("BTC", "ETH", "SOL")
BASE_FEATURE_COLUMNS = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
)
QUANTILES = {"BTC": 0.70, "ETH": 0.80, "SOL": 0.90}
REGIME_ID = "SIDEWAYS_LOWVOL"
EMBARGO_BARS = 3


def _synthetic_frames() -> dict[str, pd.DataFrame]:
    rows = 485 * 24
    index = pd.date_range("2025-01-01", periods=rows, freq="h", tz="UTC")
    elapsed = np.arange(rows, dtype=float)
    frames: dict[str, pd.DataFrame] = {}
    for offset, symbol in enumerate(SYMBOLS):
        rng = np.random.default_rng(20260928 + offset)
        phase = offset * 0.31
        log_returns = (
            0.00025 * np.sin(elapsed / 180.0 + phase)
            + rng.normal(0.0, 0.00008, rows)
        )
        close = (100.0 + offset * 25.0) * np.exp(np.cumsum(log_returns))
        open_ = np.r_[close[0], close[:-1]]
        frame = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close) * 1.001,
                "low": np.minimum(open_, close) * 0.999,
                "close": close,
                "volume": rng.lognormal(5.0, 0.3, rows),
                "ema24": pd.Series(close, index=index).ewm(span=24, adjust=False).mean(),
                "ema96": pd.Series(close, index=index).ewm(span=96, adjust=False).mean(),
                "regime_id": REGIME_ID,
            },
            index=index,
        )
        for column in BASE_FEATURE_COLUMNS:
            frame[column] = rng.normal(0.0, 1.0, rows)
        frame["return24"] = np.log(close / pd.Series(close, index=index).shift(24)).fillna(0.0)
        frame["range"] = rng.uniform(0.001, 0.02, rows)
        frame["range20_mean"] = rng.uniform(0.001, 0.02, rows)
        frames[symbol] = frame
    return frames


def _assert_all_bar_masks_equal(
    expected: dict[str, pd.Series], actual: dict[str, pd.DataFrame]
) -> None:
    assert set(expected) == set(actual)
    for symbol in sorted(expected):
        expected_mask = expected[symbol]
        actual_mask = actual[symbol]["setup"]
        assert expected_mask.dtype == bool
        assert actual_mask.dtype == bool
        assert expected_mask.index.equals(actual_mask.index)
        np.testing.assert_array_equal(
            expected_mask.to_numpy(dtype=bool),
            actual_mask.to_numpy(dtype=bool),
            err_msg=f"{symbol}: all-bar SHORT setup masks differ",
        )


def test_independent_reference_matches_explicit_partial_forecast_prefix():
    frames = {symbol: frame.iloc[:-17].copy() for symbol, frame in _synthetic_frames().items()}
    production, evidence = generate_registered_short_signals(
        frames, regime_id=REGIME_ID, quantiles=QUANTILES, embargo_bars=EMBARGO_BARS,
        final_inference_policy="score_observed_prefix",
    )
    reference = generate_reference_short_signal_masks(
        frames, regime_id=REGIME_ID, quantiles=QUANTILES, embargo_bars=EMBARGO_BARS,
        final_inference_policy="score_observed_prefix",
    )
    _assert_all_bar_masks_equal(reference, production)
    assert all(item["inference_interval"]["partial"] for item in evidence if item["fold"] == 3)


@pytest.fixture(scope="module")
def differential_run():
    frames = _synthetic_frames()
    production, _production_evidence = generate_registered_short_signals(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )
    reference = generate_reference_short_signal_masks(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )
    return frames, production, reference


def test_independent_h96_rolling_oracle_matches_production_on_every_bar(differential_run):
    frames, production, reference = differential_run

    assert TRAIN_LOOKBACK_BARS == 365 * 24
    assert CALIBRATION_BARS == 30 * 24
    assert INFERENCE_BARS == 30 * 24
    assert all(len(frame) == 485 * 24 for frame in frames.values())
    _assert_all_bar_masks_equal(reference, production)

    # The full-mask comparison above includes warmup, fit, and calibration
    # bars. These pre-inference rows must remain explicit False values.
    first_inference_pos = TRAIN_LOOKBACK_BARS + CALIBRATION_BARS
    for symbol in SYMBOLS:
        assert not reference[symbol].iloc[:first_inference_pos].any()
        assert reference[symbol].index.equals(frames[symbol].index)


def test_all_bar_comparison_detects_a_deliberately_altered_mask(differential_run):
    _frames, production, reference = differential_run
    altered = {symbol: frame.copy() for symbol, frame in production.items()}
    altered["BTC"].iloc[0, altered["BTC"].columns.get_loc("setup")] = True

    with pytest.raises(AssertionError, match="all-bar SHORT setup masks differ"):
        _assert_all_bar_masks_equal(reference, altered)


def test_independent_reference_suppresses_target_regime_row_with_unavailable_context():
    frames = _synthetic_frames()
    for frame in frames.values():
        frame["context_available"] = True
    first_inference = TRAIN_LOOKBACK_BARS + CALIBRATION_BARS
    unavailable_pos = first_inference + 5
    stamp = frames["BTC"].index[unavailable_pos]
    frames["BTC"].loc[stamp, "context_available"] = False

    production, _evidence = generate_registered_short_signals(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )
    reference = generate_reference_short_signal_masks(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )

    assert not production["BTC"].loc[stamp, "setup"]
    assert not production["BTC"].loc[stamp, "context_available"]
    assert not reference["BTC"].loc[stamp]


def test_explicit_context_availability_excludes_training_calibration_and_inference_rows():
    frames = _synthetic_frames()
    for frame in frames.values():
        frame["context_available"] = True
    positions = {
        "training": TRAIN_LOOKBACK_BARS - 200,
        "calibration": TRAIN_LOOKBACK_BARS + 5,
        "inference": TRAIN_LOOKBACK_BARS + CALIBRATION_BARS + 5,
    }
    baseline, baseline_evidence = generate_registered_short_signals(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )
    for pos in positions.values():
        frames["BTC"].iloc[pos, frames["BTC"].columns.get_loc("context_available")] = False

    production, evidence = generate_registered_short_signals(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )
    reference = generate_reference_short_signal_masks(
        frames,
        regime_id=REGIME_ID,
        quantiles=QUANTILES,
        embargo_bars=EMBARGO_BARS,
    )
    _assert_all_bar_masks_equal(reference, production)

    baseline_first = next(item for item in baseline_evidence if item["symbol"] == "BTC" and item["fold"] == 1)
    mutated_first = next(item for item in evidence if item["symbol"] == "BTC" and item["fold"] == 1)
    assert mutated_first["training_rows"] == baseline_first["training_rows"] - 1
    assert mutated_first["calibration_interval"]["rows"] == baseline_first["calibration_interval"]["rows"] - 1
    assert mutated_first["inference_interval"]["feature_rows"] == baseline_first["inference_interval"]["feature_rows"] - 1
    for pos in positions.values():
        assert not production["BTC"].iloc[pos]["setup"]
        assert not reference["BTC"].iloc[pos]
    assert baseline["BTC"].index.equals(frames["BTC"].index)


def test_independent_label_availability_is_97_bars_and_tail_is_unavailable():
    index = pd.date_range("2026-01-01", periods=140, freq="h", tz="UTC")
    frame = pd.DataFrame({"open": np.arange(100.0, 240.0)}, index=index)

    labels, available_at = _independent_h96_labels(frame)

    assert LABEL_AVAILABLE_AFTER_BARS == 97
    assert labels.iloc[10] == pytest.approx(
        (frame["open"].iloc[11] - frame["open"].iloc[107])
        / frame["open"].iloc[11]
        * 10_000.0
        - 20.0
    )
    assert available_at.iloc[10] == index[10] + pd.Timedelta(97, unit="h")
    assert labels.iloc[-97:].isna().all()


def test_training_rows_require_strict_availability_after_embargo():
    index = pd.date_range("2026-01-01", periods=220, freq="h", tz="UTC")
    labels = pd.Series(1.0, index=index)
    available_at = pd.Series(index + pd.Timedelta(97, unit="h"), index=index)
    regime = np.ones(len(index), dtype=bool)
    feature_ready = np.ones(len(index), dtype=bool)
    feature_ready[7] = False
    cutoff_pos = 150

    selected = _eligible_training_positions(
        index,
        cutoff_pos,
        regime,
        feature_ready,
        labels,
        available_at,
        embargo_bars=3,
    )

    # Position 49 is strictly before the cutoff after embargo; position 50
    # lands exactly on the cutoff and is excluded by the strict purge rule.
    np.testing.assert_array_equal(selected, np.r_[np.arange(7), np.arange(8, 50)])
