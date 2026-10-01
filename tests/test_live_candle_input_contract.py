import json
from threading import Lock
from types import SimpleNamespace

import pandas as pd
import pytest

from live_trading.core.data_fetcher import DataFetcher


REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")
OPTIONAL_RAW_COLUMNS = (
    "quote_volume",
    "num_trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
)


def _fetcher(candles=None):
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
    fetcher._last_ws_event = None
    fetcher._candle_closed_event = None
    fetcher.stream_archive = None
    return fetcher


def _candle_rows(timestamps):
    return pd.DataFrame(
        {
            "open": [100.0] * len(timestamps),
            "high": [105.0] * len(timestamps),
            "low": [95.0] * len(timestamps),
            "close": [102.0] * len(timestamps),
            "volume": [12.0] * len(timestamps),
        },
        index=pd.DatetimeIndex(timestamps),
    )


def test_rest_and_websocket_preserve_the_same_binance_raw_kline_fields():
    timestamp_ms = 1_789_000_000_000
    timestamp = pd.to_datetime(timestamp_ms, unit="ms")
    raw_kline = [
        timestamp_ms,
        "100",
        "105",
        "95",
        "102",
        "12",
        timestamp_ms + 3_599_999,
        "1200.5",
        "37",
        "7.5",
        "750.25",
        "0",
    ]
    fetcher = _fetcher()
    rest = fetcher._to_dataframe([raw_kline])
    websocket_kline = {
        "t": timestamp_ms,
        "o": "100",
        "h": "105",
        "l": "95",
        "c": "102",
        "v": "12",
        "q": "1200.5",
        "n": 37,
        "V": "7.5",
        "Q": "750.25",
        "x": False,
    }
    fetcher._handle_ws_message(json.dumps({"e": "kline", "k": websocket_kline}))
    websocket = fetcher.candles

    canonical_columns = set(REQUIRED_COLUMNS + OPTIONAL_RAW_COLUMNS)
    assert set(rest.columns) == canonical_columns
    assert set(websocket.columns) & canonical_columns == canonical_columns
    for column in REQUIRED_COLUMNS + OPTIONAL_RAW_COLUMNS:
        assert rest.loc[timestamp, column] == pytest.approx(websocket.loc[timestamp, column])
    assert websocket.loc[timestamp, "num_trades"] == 37


@pytest.mark.parametrize(
    ("timestamps", "message"),
    [
        (["2026-01-01 01:00", "2026-01-01 00:00"], "not sorted"),
        (["2026-01-01 00:00", "2026-01-01 00:00"], "duplicates"),
    ],
)
def test_incoming_batch_rejects_unsorted_or_duplicate_timestamps(timestamps, message):
    fetcher = _fetcher()

    with pytest.raises(ValueError, match=message):
        fetcher._merge_candles(_candle_rows(timestamps))

    assert fetcher.candles is None


@pytest.mark.parametrize(
    ("incoming_close", "expected_close"),
    [(102.0, 102.0), (103.0, 103.0)],
    ids=["idempotent", "updated"],
)
def test_single_bar_overlap_with_cached_current_candle_is_valid(
    incoming_close, expected_close
):
    timestamp = pd.Timestamp("2026-01-01 00:00")
    cached = _candle_rows([timestamp])
    fetcher = _fetcher(cached)
    incoming = _candle_rows([timestamp])
    incoming.loc[timestamp, "close"] = incoming_close
    incoming.loc[timestamp, "high"] = max(105.0, incoming_close)

    merged = fetcher._merge_candles(incoming)

    assert len(merged) == 1
    assert merged.index[0] == timestamp
    assert merged.loc[timestamp, "close"] == expected_close


def test_six_column_fallback_does_not_invent_raw_flow_fields():
    timestamp_ms = 1_789_000_000_000
    frame = _fetcher()._to_dataframe(
        [[timestamp_ms, "100", "105", "95", "102", "12"]]
    )

    assert set(frame.columns) == set(REQUIRED_COLUMNS)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [("quote_volume", "bad"), ("num_trades", 1.5), ("taker_buy_volume", float("inf"))],
)
def test_malformed_present_raw_fields_fail_closed(column, bad_value):
    timestamp = pd.Timestamp("2026-01-01 00:00")
    row = {
        "open": 100.0,
        "high": 105.0,
        "low": 95.0,
        "close": 102.0,
        "volume": 12.0,
        column: bad_value,
    }
    fetcher = _fetcher()

    with pytest.raises(ValueError):
        fetcher._merge_candles(pd.DataFrame([row], index=[timestamp]))

    assert fetcher.candles is None
