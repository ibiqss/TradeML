import numpy as np
import pandas as pd

from analysis.strategy_factory.execution_overlay_runner import run_overlay


def _frame(start="2026-01-01T05:00:00Z", periods=620):
    index = pd.date_range(start, periods=periods, freq="5min", tz="UTC")
    close = 100.0 + np.arange(periods, dtype=float) * 0.01
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close + 0.02,
        },
        index=index,
    )


def _parent():
    return pd.DataFrame(
        [
            {
                "candidate_id": "LONG_FROZEN_CORE_69K",
                "candidate_version": "parent_v1",
                "signal_time": "2026-01-01T00:00:00Z",
                "entry_time": "2026-01-01T05:00:00Z",
                "exit_time": "2026-01-03T05:00:00Z",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "gross_return_bps": 100.0,
                "cost_bps": 20.0,
                "net_return_bps": 80.0,
                "symbol": "BTC",
                "side": "LONG",
            }
        ]
    )


def test_overlay_produces_control_and_all_timing_variants_without_signals():
    result = run_overlay(_parent(), {"BTC": _frame(), "ETH": _frame(), "SOL": _frame()})
    assert result["active_shadow_unchanged"] is True
    assert result["live_execution_enabled"] is False
    assert result["status"]["observation_eligibility"] == "BLOCKED"
    rows = result["rows"]
    assert sum(row["mode"] == "BASE_1H_REFERENCE" for row in rows) == 1
    assert sum(row["mode"] == "5M_ATTRIBUTION_OHLC" for row in rows) == 5
    assert sum(row["mode"] == "5M_EXECUTABLE_QUOTE" for row in rows) == 5
    expired = [row for row in rows if row["timing_variant"] == "offset_12"]
    assert expired and all(row["status"] == "MISSED_ENTRY" for row in expired)
    filled = [row for row in rows if row["mode"] == "5M_ATTRIBUTION_OHLC" and row["status"] == "FILLED"]
    assert filled
    assert all(row["fill_type"] == "OHLC_NEXT_OPEN_REFERENCE" for row in filled)
    assert all(row["entry_price"] != row["exit_price"] for row in filled)


def test_missing_quote_archive_is_not_reported_as_executable_fill():
    result = run_overlay(_parent(), {"BTC": _frame(), "ETH": _frame(), "SOL": _frame()})
    quote_rows = [row for row in result["rows"] if row["mode"] == "5M_EXECUTABLE_QUOTE"]
    assert quote_rows
    assert all(row["status"] in {"NON_COMPARABLE", "MISSED_ENTRY"} for row in quote_rows)
    assert result["status"]["economic_status"] == "NON_COMPARABLE"
    assert result["checks"]["quote_freshness_depth"]["status"] == "NOT_VALIDATED"


def test_timestamped_quote_depth_can_produce_observed_quote_paper_fill():
    frame = _frame()
    quote = pd.DataFrame(
        {
            "event_time": frame.index.astype(str),
            "received_at": frame.index.astype(str),
            "bids": [[[99.9, 10.0]] for _ in range(len(frame))],
            "asks": [[[100.1, 10.0]] for _ in range(len(frame))],
        },
        index=frame.index,
    )
    result = run_overlay(
        _parent(),
        {"BTC": frame, "ETH": frame, "SOL": frame},
        quote_frames={"BTC": quote},
    )
    row = next(
        row
        for row in result["rows"]
        if row["mode"] == "5M_EXECUTABLE_QUOTE" and row["timing_variant"] == "offset_0"
    )
    assert row["status"] == "FILLED"
    assert row["fill_type"] == "OBSERVED_QUOTE_PAPER"
    assert row["spread_bps"] is None


def test_gap_in_5m_path_is_fail_closed():
    frame = _frame()
    frame = frame.drop(frame.index[10])
    result = run_overlay(_parent(), {"BTC": frame, "ETH": _frame(), "SOL": _frame()})
    attribution = [row for row in result["rows"] if row["mode"] == "5M_ATTRIBUTION_OHLC"]
    assert any(row["status"] == "NON_COMPARABLE" for row in attribution)
