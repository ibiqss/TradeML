from threading import Lock
from types import SimpleNamespace

import pandas as pd
import pytest

from data.candle_clock import HISTORICAL_AVAILABILITY_BASIS
from live_trading.core.data_fetcher import DataFetcher


DECISION = pd.Timestamp("2026-01-01T03:00:05Z")


def _candles(opens):
    return pd.DataFrame(
        {
            "open": [100.0] * len(opens),
            "high": [105.0] * len(opens),
            "low": [95.0] * len(opens),
            "close": [102.0] * len(opens),
            "volume": [12.0] * len(opens),
        },
        index=pd.DatetimeIndex(opens),
    )


def _fetcher(candles):
    fetcher = DataFetcher.__new__(DataFetcher)
    fetcher.config = SimpleNamespace(
        symbol="SOL/USDT",
        timeframe="1h",
        data_skew_max_bps=1000.0,
    )
    fetcher.candles = candles
    fetcher._candles_lock = Lock()
    fetcher._skew_max_bps = 0.0
    fetcher._skew_events = 0
    fetcher._last_skew_bps = 0.0
    fetcher._last_skew_ts = None
    return fetcher


def test_fresh_closed_candles_are_ready_and_mark_availability_assumed():
    fetcher = _fetcher(
        _candles(pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1h"))
    )

    result = fetcher.get_analysis_candles(min_bars=1, decision_at=DECISION)

    assert result is not None
    assert len(result) == 3
    assert result.index[-1] == pd.Timestamp("2026-01-01T02:00:00Z")
    assert result.attrs["availability_basis"] == HISTORICAL_AVAILABILITY_BASIS
    assert result.attrs["observed_available_at"] is None
    assert "available_at" not in result.columns


def test_closed_candles_reject_internal_gap(caplog):
    fetcher = _fetcher(_candles(["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z"]))

    result = fetcher.get_analysis_candles(min_bars=1, decision_at=DECISION)

    assert result is None
    assert "candle timestamp continuity" in caplog.text


def test_closed_candles_reject_a_trailing_stale_bar(caplog):
    fetcher = _fetcher(
        _candles(pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1h"))
    )

    result = fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T04:00:05Z"),
    )

    assert result is None
    assert "expected latest closed candle" in caplog.text


def test_closed_candles_reject_a_retained_bar_that_closes_after_decision(caplog):
    fetcher = _fetcher(
        _candles(pd.date_range("2026-01-01T00:00:00Z", periods=4, freq="1h"))
    )

    result = fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T01:30:00Z"),
    )

    assert result is None
    assert "after decision_at" in caplog.text


def test_closed_candles_drop_an_unfinished_final_bar_using_grace():
    fetcher = _fetcher(
        _candles(pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1h"))
    )

    result = fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T02:59:59Z"),
    )

    assert result is not None
    assert list(result.index) == list(
        pd.date_range("2026-01-01T00:00:00Z", periods=2, freq="1h")
    )


@pytest.mark.parametrize("include_next_open", [False, True])
def test_close_grace_cannot_be_bypassed_by_next_open_candle(include_next_open):
    count = 4 if include_next_open else 3
    fetcher = _fetcher(
        _candles(pd.date_range("2026-01-01T00:00:00Z", periods=count, freq="1h"))
    )

    assert fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T03:00:00Z"),
    ) is None

    # The 02:00 candle closed one second ago, but the two-second grace has
    # not elapsed. Neither cache shape may emit a fresh decision frame.
    assert fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T03:00:01Z"),
    ) is None

    ready = fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T03:00:03Z"),
    )
    assert ready is not None
    assert ready.index[-1] == pd.Timestamp("2026-01-01T02:00:00Z")


def test_closed_candles_reject_duplicate_timestamps(caplog):
    fetcher = _fetcher(
        _candles(
            [
                "2026-01-01T00:00:00Z",
                "2026-01-01T01:00:00Z",
                "2026-01-01T01:00:00Z",
                "2026-01-01T02:00:00Z",
            ]
        )
    )

    result = fetcher.get_analysis_candles(min_bars=1, decision_at=DECISION)

    assert result is None
    assert "duplicates" in caplog.text


def test_closed_candles_reject_out_of_order_timestamps(caplog):
    fetcher = _fetcher(
        _candles(["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z", "2026-01-01T01:00:00Z"])
    )

    result = fetcher.get_analysis_candles(min_bars=1, decision_at=DECISION)

    assert result is None
    assert "out of order" in caplog.text


def test_existing_rest_websocket_overlap_remains_contiguous_and_ready():
    opens = pd.date_range("2026-01-01T00:00:00Z", periods=2, freq="1h")
    fetcher = _fetcher(_candles(opens))
    incoming = _candles(pd.date_range("2026-01-01T01:00:00Z", periods=2, freq="1h"))

    fetcher._merge_candles(incoming)
    result = fetcher.get_analysis_candles(min_bars=1, decision_at=DECISION)

    assert result is not None
    assert list(result.index) == list(
        pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1h")
    )


def test_open_bar_mode_keeps_in_progress_candle_but_checks_internal_gaps():
    candles = _candles(
        pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1h")
    )
    fetcher = _fetcher(candles)

    result = fetcher.get_analysis_candles(
        min_bars=3,
        closed_only=False,
        decision_at=pd.Timestamp("2026-01-01T02:30:00Z"),
    )

    assert result is not None
    assert len(result) == 3
    assert result.index[-1] == pd.Timestamp("2026-01-01T02:00:00Z")


def test_open_bar_mode_rejects_internal_gaps():
    fetcher = _fetcher(
        _candles(["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z"])
    )

    result = fetcher.get_analysis_candles(
        min_bars=1,
        closed_only=False,
        decision_at=DECISION,
    )

    assert result is None


def test_decision_at_must_be_timezone_aware(caplog):
    fetcher = _fetcher(
        _candles(pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1h"))
    )

    result = fetcher.get_analysis_candles(
        min_bars=1,
        decision_at=pd.Timestamp("2026-01-01T03:00:05"),
    )

    assert result is None
    assert "decision_at must be" in caplog.text
