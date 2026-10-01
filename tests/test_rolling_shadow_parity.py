from __future__ import annotations

import pandas as pd

from analysis.rolling_shadow_parity import canonical_trade_reference, compare_trade


def _snapshot():
    index = pd.date_range("2026-08-20T00:00:00Z", periods=220, freq="5min")
    rows = []
    for timestamp in index:
        rows.append(
            {
                "timestamp": timestamp.isoformat(),
                "open": 100.0,
                "high": 100.4,
                "low": 99.6,
                "close": 100.0,
                "volume": 10.0,
                "atr": 1.0,
                "atr14": 1.0,
                "atr_rel288": 1.0,
                "ret48": 0.0,
                "high48_prev": 100.0,
                "close_location": 0.5,
                "flow12": 0.0,
                "open_interest_ready": True,
            }
        )
    impulse = rows[-5]
    impulse.update(
        {
            "open": 100.0,
            "high": 102.2,
            "low": 99.9,
            "close": 102.0,
            "atr_rel288": 1.3,
            "ret48": 0.02,
            "high48_prev": 100.0,
            "close_location": 0.8,
            "flow12": 0.0,
        }
    )
    for row in rows[-4:-1]:
        row.update({"high": 101.4, "low": 101.0, "close": 101.2})
    rows[-1].update(
        {
            "open": 101.2,
            "high": 101.7,
            "low": 101.0,
            "close": 101.5,
            "flow12": 0.03,
            "close_location": 0.7,
        }
    )
    return {
        "symbol": "ETH/USDT",
        # Old runtime bug: raw/open candle clock was one bar ahead.
        "candle_time": (index[-1] + pd.Timedelta(minutes=5)).isoformat(),
        "input_hash": "fixture-hash",
        "rows": rows,
    }


def _bundle():
    return {
        "bundle_id": "b",
        "bundle_hash": "bh",
        "run_id": "r",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
        "candidate_version": "v",
        "component": "high_vol_long::impulse_pullback_reclaim::5m::h120",
        "side": "LONG",
        "timeframe": "5m",
        "symbols": ["ETH/USDT", "SOL/USDT"],
        "parity_scenario_id": "r:base:canonical",
        "research_scenario_id": "base",
        "execution_profile": {
            "profile_id": "fixture_5m_h3",
            "timeframe": "5m",
            "horizon_bars": 3,
            "fee_bps_per_side": 5.0,
            "slippage_bps_per_side": 5.0,
            "leverage": 10.0,
            "entry_latency_bars": 0,
        },
        "strategy_parameters": {
            "exit_policy": {
                "type": "atr_break_even_trailing_time",
                "time_stop_bars": 3,
                "stop_atr_mult": 3.5,
                "target_rr": 0.0,
                "break_even_rr": 1.5,
                "trailing_activation_rr": 2.0,
                "trailing_atr_mult": 1.5,
            }
        },
    }


def test_rolling_reference_detects_old_n_plus_2_timing():
    snapshot = _snapshot()
    signal_time = pd.Timestamp(snapshot["rows"][-1]["timestamp"])
    future_index = pd.date_range(signal_time + pd.Timedelta(minutes=5), periods=5, freq="5min")
    future = pd.DataFrame(
        {
            "open": [101.6] * 5,
            "high": [102.0] * 5,
            "low": [101.0] * 5,
            "close": [101.7] * 5,
            "volume": [10.0] * 5,
        },
        index=future_index,
    )
    reference = canonical_trade_reference(snapshot, _bundle(), future)
    assert reference["status"] == "REFERENCE_READY"
    assert pd.Timestamp(reference["reference"]["entry_time"]) == future_index[0]
    actual = {
        "timeframe": "5m",
        "signal_time": snapshot["candle_time"],
        "entry_time": future_index[1],
        "exit_time": future_index[3],
        "raw_entry_price": 101.6,
        "raw_exit_price": 101.7,
        "exit_reason": "MAX_TIME",
        "net_return_bps": -10.0,
    }
    compared = compare_trade(reference, actual)
    assert compared["status"] == "TIMING_MISMATCH"
    assert compared["comparison"]["signal_timing_delta_bars"] == 1.0
    assert compared["comparison"]["entry_timing_delta_bars"] == 1.0


def test_rolling_reference_finalizes_stop_before_full_horizon():
    snapshot = _snapshot()
    signal_time = pd.Timestamp(snapshot["rows"][-1]["timestamp"])
    future = pd.DataFrame(
        {
            "open": [101.6],
            "high": [101.7],
            "low": [90.0],
            "close": [95.0],
            "volume": [10.0],
        },
        index=[signal_time + pd.Timedelta(minutes=5)],
    )
    reference = canonical_trade_reference(snapshot, _bundle(), future)
    assert reference["status"] == "REFERENCE_READY"
    assert reference["reference_coverage_mode"] == "causally_final_early_exit"
    assert reference["reference"]["exit_reason"] == "STOP"
