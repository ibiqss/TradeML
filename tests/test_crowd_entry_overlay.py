import numpy as np
import pandas as pd
import pytest

from tools.crowd_entry_overlay import gate_episodes, price_rejection


def hourly(days=4):
    index = pd.date_range("2023-01-01 01:00", periods=24 * days, freq="h", tz="UTC")
    return pd.DataFrame({"open": 100.0, "high": 110.0, "low": 90.0, "close": 100.0}, index=index)


def rejection_frame():
    bars = hourly()
    bars.loc["2023-01-02 01:00+00:00", "high"] = 111.0
    bars.loc["2023-01-03 01:00+00:00", "low"] = 89.0
    return bars


def test_closed_day_strict_rejections_and_no_future_leakage():
    bars = rejection_frame()
    result = price_rejection(bars)
    assert result.loc["2023-01-02", ["long", "short", "valid"]].tolist() == [False, False, False]
    assert result.loc["2023-01-03", ["long", "short", "valid"]].tolist() == [False, True, True]
    assert result.loc["2023-01-04", ["long", "short", "valid"]].tolist() == [True, False, True]
    truncated = price_rejection(bars.loc[:"2023-01-03 00:00+00:00"])
    pd.testing.assert_frame_equal(result.loc[:"2023-01-03"], truncated)
    # The close of the next hour cannot alter the current 00:00 decision.
    bars.loc["2023-01-03 01:00+00:00", "high"] = 1000
    assert price_rejection(bars).loc["2023-01-03", "short"]


@pytest.mark.parametrize("field,value", [("high", 110.0), ("close", 110.0)])
def test_short_equality_blocks(field, value):
    bars = rejection_frame()
    bars.loc["2023-01-02 01:00+00:00" if field == "high" else "2023-01-03 00:00+00:00", field] = value
    assert not price_rejection(bars).loc["2023-01-03", "short"]


@pytest.mark.parametrize("field,value", [("low", 90.0), ("close", 90.0)])
def test_long_equality_blocks(field, value):
    bars = rejection_frame()
    bars.loc["2023-01-03 01:00+00:00" if field == "low" else "2023-01-04 00:00+00:00", field] = value
    assert not price_rejection(bars).loc["2023-01-04", "long"]


@pytest.mark.parametrize("damage", ["gap", "duplicate", "nonfinite", "bad_ohlc", "off_hour"])
def test_invalid_hour_blocks_current_and_following_reference_day(damage):
    bars = rejection_frame()
    timestamp = pd.Timestamp("2023-01-02 12:00", tz="UTC")
    if damage == "gap":
        bars = bars.drop(timestamp)
    elif damage == "duplicate":
        bars = pd.concat([bars, bars.loc[[timestamp]]])
    elif damage == "nonfinite":
        bars.loc[timestamp, "open"] = np.inf
    elif damage == "bad_ohlc":
        bars.loc[timestamp, "low"] = 120.0
    else:
        bars = bars.rename(index={timestamp: timestamp + pd.Timedelta(minutes=1)})
    result = price_rejection(bars)
    assert not result.loc["2023-01-03", "valid"]
    assert not result.loc["2023-01-04", "valid"]
    assert not result.loc["2023-01-03", "short"]
    assert not result.loc["2023-01-04", "long"]


def test_entire_missing_day_does_not_bridge_reference():
    bars = hourly(5).drop(hourly(5).loc["2023-01-02 01:00+00:00":"2023-01-03 00:00+00:00"].index)
    result = price_rejection(bars)
    assert not result.loc["2023-01-03", "valid"]
    assert not result.loc["2023-01-04", "valid"]
    assert result.loc["2023-01-05", "valid"]


def test_episode_flip_block_and_continuation_preserve_actual_size():
    index = pd.date_range("2023-01-01", periods=9, freq="D", tz="UTC")
    baseline = pd.Series([0, 0.1, 0.2, -0.4, -0.3, 0, -0.5, -0.7, 0], index=index)
    confirms = pd.DataFrame({"long": True, "short": False, "valid": True}, index=index)
    confirms.loc[index[4], "short"] = True  # Cannot enter a rejected episode late.
    confirms.loc[index[6], "short"] = True
    confirms.loc[index[7], "valid"] = False  # Not reconsidered after accepted entry.
    result = gate_episodes(baseline, confirms)
    assert result.weight.tolist() == [0, 0.1, 0.2, 0, 0, 0, -0.5, -0.7, 0]
    assert result.episode_start.tolist() == [False, True, False, True, False, False, True, False, False]
    assert result.episode_verdict.tolist() == [None, "accepted", "accepted", "blocked_confirmation", "blocked_confirmation", None, "accepted", "accepted", None]


def test_all_valid_allowed_is_exact_baseline_parity():
    index = pd.date_range("2023-01-01", periods=8, freq="D", tz="UTC")
    baseline = pd.Series([0, 0.12, 0.6, -0.2, -0.3, 0, -0.7, 0], index=index, name="baseline")
    confirmation = pd.DataFrame({"long": True, "short": True, "valid": True}, index=index)
    pd.testing.assert_series_equal(gate_episodes(baseline, confirmation).weight, baseline, check_names=False)


def test_missing_confirmation_blocks_entire_episode():
    index = pd.date_range("2023-01-01", periods=4, freq="D", tz="UTC")
    baseline = pd.Series([0.0, 1.0, 2.0, 0.0], index=index)
    confirms = pd.DataFrame({"long": True, "short": True, "valid": True}, index=index.delete(1))
    result = gate_episodes(baseline, confirms)
    assert result.weight.tolist() == [0, 0, 0, 0]
    assert result.episode_verdict.tolist() == [None, "blocked_missing", "blocked_missing", None]


def test_rejects_naive_or_discontinuous_inputs():
    bars = hourly()
    bars.index = bars.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        price_rejection(bars)
    index = pd.DatetimeIndex(["2023-01-01", "2023-01-03"], tz="UTC")
    confirms = pd.DataFrame({"long": True, "short": True, "valid": True}, index=index)
    with pytest.raises(ValueError, match="every daily"):
        gate_episodes(pd.Series([0.0, 1.0], index=index), confirms)
