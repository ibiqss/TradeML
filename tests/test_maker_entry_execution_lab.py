from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.maker_entry_execution_lab import _simulate_trade


def _bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [100.0, 100.2, 100.4],
            "high": [100.4, 100.6, 100.7],
            "low": [99.95, 99.7, 100.1],
            "close": [100.2, 100.4, 100.5],
        },
        index=pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="5min"),
    )


def _trade(side: str = "LONG") -> dict:
    return {
        "candidate_id": "X",
        "symbol": "BTC",
        "side": side,
        "entry_time": "2026-01-01T00:00:00Z",
        "exit_time": "2026-01-01T00:20:00Z",
        "entry_price": 100.0,
        "exit_price": 102.0 if side == "LONG" else 98.0,
        "gross_return_bps": 200.0,
        "funding_pnl_bps": 0.0,
    }


def test_maker_entry_waits_for_actual_touch_and_reports_improvement():
    result = _simulate_trade(_trade(), _bars(), limit_offset_bps=20.0, timeout_bars=3, unfilled_policy="cancel")
    assert result["status"] == "FILLED_MAKER"
    assert result["fill_latency_minutes"] == 5.0
    assert round(result["entry_price_improvement_bps"], 6) == 20.0
    assert result["execution_cost_bps"] == 12.0


def test_unfilled_cancel_attributes_missed_winner():
    result = _simulate_trade(_trade(), _bars(), limit_offset_bps=100.0, timeout_bars=1, unfilled_policy="cancel")
    assert result["cancelled"] is True
    assert result["economic_net_return_bps"] == 0.0
    assert result["missed_winner_bps"] > 0.0


def test_unfilled_fallback_uses_later_taker_price():
    result = _simulate_trade(_trade(), _bars(), limit_offset_bps=100.0, timeout_bars=1, unfilled_policy="fallback_taker")
    assert result["status"] == "FILLED_FALLBACK_TAKER"
    assert result["fallback_taker"] is True
    assert result["actual_entry_price"] == 100.2
    assert result["execution_cost_bps"] == 20.0


def test_short_return_uses_entry_notional_denominator():
    result = _simulate_trade(_trade("SHORT"), _bars(), limit_offset_bps=0.0, timeout_bars=1, unfilled_policy="cancel")
    assert result["gross_return_bps"] == 200.0
    assert result["economic_net_return_bps"] == 188.0
