from __future__ import annotations

import json

import pandas as pd
import pytest

from analysis.strategy_factory.five_strategy_execution_stress_lab import (
    _causal_slippage_bps,
    _scenario_trade_rows,
    build_execution_cost_snapshot,
)


def _profile():
    return {
        "fallback_fees_bps": {"maker": 2.0, "taker": 5.0},
        "fee_snapshot_ttl_hours": 24,
    }


def test_fee_snapshot_fails_conservative_and_contains_no_secret(monkeypatch):
    monkeypatch.setattr(
        "analysis.strategy_factory.five_strategy_execution_stress_lab._account_fees",
        lambda: (_ for _ in ()).throw(RuntimeError("secret-value")),
    )
    snapshot = build_execution_cost_snapshot(_profile(), refresh_account_fees=True)
    assert snapshot["source"] == "FALLBACK_CONSERVATIVE"
    assert snapshot["fees"]["BTC"] == {"maker_bps": 2.0, "taker_bps": 5.0}
    assert "secret-value" not in json.dumps(snapshot)


def test_fee_snapshot_hash_does_not_depend_on_timestamp():
    first = build_execution_cost_snapshot(_profile())
    second = build_execution_cost_snapshot(_profile())
    assert first["snapshot_hash"] == second["snapshot_hash"]
    assert first["snapshot_id"] == second["snapshot_id"]


def test_slippage_is_adverse_and_increases_with_participation():
    bar = pd.Series({"atr14_bps": 20.0, "range_bps": 30.0, "quote_volume": 100_000.0})
    small = _causal_slippage_bps(bar, 100.0)
    large = _causal_slippage_bps(bar, 20_000.0)
    assert small >= 1.0
    assert large > small


class _Context:
    def __init__(self, frame):
        self.frame = frame


def test_hostile_scenario_has_at_least_100_bps_round_trip_cost():
    index = pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z", "2026-01-01T00:10:00Z"])
    context = pd.DataFrame(
        {"open": [100, 100, 100], "high": [101, 101, 101], "low": [99, 99, 99], "close": [100, 100, 100], "quote_volume": [1e6] * 3, "atr14_bps": [20] * 3, "range_bps": [20] * 3},
        index=index,
    )
    raw = pd.DataFrame([{
        "candidate_id": "X", "symbol": "BTC", "side": "LONG",
        "entry_time": pd.Timestamp("2026-01-01T00:05:00Z"), "exit_time": pd.Timestamp("2026-01-01T00:10:00Z"),
        "entry_price": 100.0, "exit_price": 102.0, "gross_return_bps": 200.0,
        "funding_pnl_bps": 0.0, "funding_covered": True,
    }])
    scenario = {"id": "S3_HOSTILE_100", "fee_mode": "snapshot", "slippage_mode": "causal", "funding": True, "latency_5m_bars": 1, "minimum_round_trip_cost_bps": 100.0}
    snapshot = build_execution_cost_snapshot(_profile())
    with pytest.raises(ValueError, match="NON_COMPARABLE"):
        _scenario_trade_rows(raw, scenario, snapshot, {"BTC": _Context(context)})
    context.loc[pd.Timestamp("2026-01-01T00:15:00Z")] = context.iloc[-1]
    context.loc[pd.Timestamp("2026-01-01T00:15:00Z"), "open"] = 102.0
    result = _scenario_trade_rows(raw, scenario, snapshot, {"BTC": _Context(context)})
    charged = result.iloc[0][["entry_fee_bps", "exit_fee_bps", "entry_slippage_bps", "exit_slippage_bps", "stress_extra_bps"]].sum()
    assert charged == pytest.approx(100.0)
    assert result.iloc[0]["net_return_bps"] == pytest.approx(100.0)


def test_tail_partial_fill_has_consistent_filled_notional_return_basis():
    index = pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z"])
    context = pd.DataFrame({"open": [100, 100], "high": [100, 100], "low": [100, 100], "close": [100, 100], "quote_volume": [1e6, 1e6], "atr14_bps": [0, 0], "range_bps": [0, 0]}, index=index)
    raw = pd.DataFrame([{"candidate_id": "X", "symbol": "BTC", "side": "LONG", "entry_time": index[0], "exit_time": index[1], "entry_price": 100.0, "exit_price": 102.0, "gross_return_bps": 200.0, "funding_pnl_bps": 10.0, "funding_covered": True}])
    scenario = {"id": "TAIL", "fee_mode": "zero", "slippage_mode": "zero", "funding": True, "latency_5m_bars": 0, "partial_fill_fraction": 0.5}
    result = _scenario_trade_rows(raw, scenario, build_execution_cost_snapshot(_profile()), {"BTC": _Context(context)})
    assert result.iloc[0]["gross_return_bps"] == 200.0
    assert result.iloc[0]["funding_pnl_bps"] == 10.0
    assert result.iloc[0]["fill_fraction"] == 0.5
    assert result.iloc[0]["return_basis"] == "filled_entry_notional"
    assert result.iloc[0]["net_return_bps"] == 210.0


def test_operational_latency_uses_delayed_5m_open_prices():
    index = pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z", "2026-01-01T00:10:00Z", "2026-01-01T00:15:00Z"])
    context = pd.DataFrame({"open": [100, 101, 102, 103], "high": [100, 101, 102, 103], "low": [100, 101, 102, 103], "close": [100, 101, 102, 103], "quote_volume": [1e6] * 4, "atr14_bps": [0] * 4, "range_bps": [0] * 4}, index=index)
    raw = pd.DataFrame([{"candidate_id": "X", "symbol": "BTC", "side": "LONG", "entry_time": index[0], "exit_time": index[2], "entry_price": 100.0, "exit_price": 102.0, "gross_return_bps": 200.0, "funding_pnl_bps": 0.0, "funding_covered": True}])
    scenario = {"id": "LATENCY", "fee_mode": "zero", "slippage_mode": "zero", "funding": False, "latency_5m_bars": 1}
    result = _scenario_trade_rows(raw, scenario, build_execution_cost_snapshot(_profile()), {"BTC": _Context(context)})
    assert result.iloc[0]["actual_entry_time"] == index[1]
    assert result.iloc[0]["actual_exit_time"] == index[3]
    assert result.iloc[0]["gross_return_bps"] == pytest.approx((103.0 / 101.0 - 1.0) * 10000.0)


def test_protective_stop_is_replayed_on_5m_path_before_source_exit():
    index = pd.date_range("2026-01-01T00:00:00Z", periods=4, freq="5min")
    context = pd.DataFrame(
        {
            "open": [100.0, 100.0, 92.0, 91.0],
            "high": [101.0, 100.0, 93.0, 92.0],
            "low": [99.0, 92.0, 90.0, 90.0],
            "close": [100.0, 93.0, 91.0, 91.0],
            "quote_volume": [1e6] * 4,
            "atr14_bps": [20.0] * 4,
            "range_bps": [20.0] * 4,
        },
        index=index,
    )
    raw = pd.DataFrame([{
        "candidate_id": "X", "symbol": "BTC", "side": "LONG",
        "entry_time": index[0], "exit_time": index[3], "entry_price": 100.0,
        "exit_price": 91.0, "gross_return_bps": -900.0,
        "funding_pnl_bps": 0.0, "funding_covered": True,
    }])
    scenario = {"id": "BASE", "fee_mode": "zero", "slippage_mode": "zero", "funding": False, "latency_5m_bars": 0}
    result = _scenario_trade_rows(raw, scenario, build_execution_cost_snapshot(_profile()), {"BTC": _Context(context)}, stop_map={"X": 650.0})
    row = result.iloc[0]
    assert row["stop_triggered"]
    assert row["exit_reason"] == "PROTECTIVE_STOP"
    assert row["actual_exit_time"] == index[1]
    assert row["gross_return_bps"] == pytest.approx(-650.0)


def test_protective_stop_gap_fills_at_adverse_open():
    index = pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="5min")
    context = pd.DataFrame(
        {"open": [100.0, 90.0, 90.0], "high": [100.0, 91.0, 91.0], "low": [99.0, 89.0, 89.0], "close": [100.0, 90.0, 90.0], "quote_volume": [1e6] * 3, "atr14_bps": [20.0] * 3, "range_bps": [20.0] * 3},
        index=index,
    )
    raw = pd.DataFrame([{"candidate_id": "X", "symbol": "BTC", "side": "LONG", "entry_time": index[0], "exit_time": index[2], "entry_price": 100.0, "exit_price": 90.0, "gross_return_bps": -1000.0, "funding_pnl_bps": 0.0, "funding_covered": True}])
    scenario = {"id": "BASE", "fee_mode": "zero", "slippage_mode": "zero", "funding": False, "latency_5m_bars": 0}
    row = _scenario_trade_rows(raw, scenario, build_execution_cost_snapshot(_profile()), {"BTC": _Context(context)}, stop_map={"X": 650.0}).iloc[0]
    assert row["exit_reason"] == "PROTECTIVE_STOP_GAP"
    assert row["exit_price"] == pytest.approx(90.0)
    assert row["stop_gap_cost_bps"] == pytest.approx(350.0)
    assert row["gross_return_bps"] == pytest.approx(-1000.0)
