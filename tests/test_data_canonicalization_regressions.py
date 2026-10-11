# -*- coding: utf-8 -*-

import pandas as pd
import pytest
from threading import Lock

from analysis.futures_context_features import _ensure_index
from analysis.data_feature_quality_audit import _futures_context_section, _historical_section
from analysis.evidence_ledger import futures_context_evidence
from data.futures_context import (
    context_output_path,
    load_futures_context,
    merge_context_frames,
    read_context_table,
    validate_context_frame,
)
from data.historical_loader import load_historical_ohlcv
from data.historical_schema import normalize_frame, validate_frame
from data.microstructure import (
    aggregate_aggtrades,
    merge_aggtrade_frames,
    read_aggtrade_table,
    validate_aggtrade_frame,
)
from data.update_futures_context import _timeframe_delta, update_context
from live_trading.core.data_fetcher import DataFetcher
from live_trading.core.config import BotConfig


pytestmark = pytest.mark.unit


def _historical_frame(timestamps: list[object]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [100.0] * len(timestamps),
            "high": [105.0] * len(timestamps),
            "low": [95.0] * len(timestamps),
            "close": [102.0] * len(timestamps),
            "volume": [10.0] * len(timestamps),
            "quote_volume": [1000.0] * len(timestamps),
            "num_trades": [42] * len(timestamps),
            "taker_buy_volume": [6.0] * len(timestamps),
            "taker_buy_quote_volume": [600.0] * len(timestamps),
        }
    )


def _aggtrade_bars() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "price": [100.0, 101.0],
            "quantity": [2.0, 1.0],
            "transact_time": [1700000000000, 1700000010000],
            "is_buyer_maker": [False, True],
        }
    )
    return aggregate_aggtrades(raw, symbol="SOL")


def test_loader_parses_numeric_millisecond_epochs(tmp_path):
    _historical_frame([1704067200000]).to_csv(tmp_path / "SOLUSDT_1h.csv", index=False)

    loaded = load_historical_ohlcv("SOL", tmp_path, index=False)

    assert loaded["timestamp"].iloc[0] == pd.Timestamp("2024-01-01")


def test_non_strict_normalization_preserves_rows_with_missing_schema(tmp_path):
    path = tmp_path / "SOLUSDT_1h.csv"
    pd.DataFrame(
        {
            "timestamp": [1704067200000],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [10.0],
        }
    ).to_csv(path, index=False)

    loaded = load_historical_ohlcv("SOL", tmp_path, index=False, strict=False)

    assert len(loaded) == 1
    assert loaded["taker_buy_volume"].isna().all()


def test_strict_loader_rejects_missing_required_close(tmp_path):
    frame = _historical_frame([1704067200000, 1704070800000])
    frame.loc[0, "close"] = pd.NA
    path = tmp_path / "SOLUSDT_1h.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="invalid required fields"):
        load_historical_ohlcv("SOL", tmp_path, index=False)


def test_conflicting_historical_duplicates_are_rejected():
    first = _historical_frame(["2026-01-01T00:00:00Z"])
    second = first.copy()
    second.loc[0, "close"] = 103.0

    with pytest.raises(ValueError, match="conflicting duplicate"):
        normalize_frame(pd.concat([first, second], ignore_index=True))


def test_mixed_timestamp_string_formats_are_not_dropped():
    normalized = normalize_frame(
        _historical_frame(
            [
                "2026-01-01T00:00:00Z",
                "2026-01-01 01:00:00+00:00",
            ]
        )
    )

    assert len(normalized) == 2
    assert normalized["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01T00:00:00"),
        pd.Timestamp("2026-01-01T01:00:00"),
    ]


def test_non_finite_historical_values_fail_strict_validation():
    frame = normalize_frame(_historical_frame(["2026-01-01T00:00:00Z"]))
    frame.loc[0, "high"] = float("inf")

    assert "numeric OHLCV columns contain non-finite values" in validate_frame(frame, "1h")


def test_identical_historical_duplicates_are_collapsed():
    frame = _historical_frame(["2026-01-01T00:00:00Z"])

    normalized = normalize_frame(pd.concat([frame, frame], ignore_index=True))

    assert len(normalized) == 1


def test_partial_historical_duplicate_is_not_treated_as_identical():
    first = _historical_frame(["2026-01-01T00:00:00Z"])
    second = first.copy()
    second.loc[0, "quote_volume"] = pd.NA

    with pytest.raises(ValueError, match="conflicting duplicate"):
        normalize_frame(pd.concat([first, second], ignore_index=True))


def test_aggtrade_symbol_mismatch_is_rejected():
    with pytest.raises(ValueError, match="symbol mismatch"):
        merge_aggtrade_frames(_aggtrade_bars(), symbol="BTC")


def test_raw_aggtrade_invalid_rows_fail_closed():
    raw = pd.DataFrame(
        {
            "price": [100.0, "bad"],
            "quantity": [1.0, 1.0],
            "transact_time": [1700000000000, 1700000010000],
            "is_buyer_maker": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="invalid fields"):
        aggregate_aggtrades(raw, symbol="SOL")


def test_partial_aggtrade_schema_is_rejected():
    partial = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "symbol": ["SOLUSDT"],
            "agg_trade_volume": [1.0],
        }
    )

    with pytest.raises(ValueError, match="missing columns"):
        merge_aggtrade_frames(partial, symbol="SOL")


def test_non_finite_aggtrade_values_fail_validation():
    bars = _aggtrade_bars()
    bars.loc[0, "agg_trade_quote_volume"] = float("inf")

    assert "numeric columns contain non-finite values" in validate_aggtrade_frame(bars)


def test_context_file_symbol_is_bound_to_requested_symbol(tmp_path):
    path = context_output_path("SOL", "funding", file_format="csv", context_dir=tmp_path)
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "symbol": ["ETHUSDT"],
            "funding_rate": [0.01],
            "mark_price": [100.0],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="symbol mismatch"):
        load_futures_context("SOL", "funding", context_dir=tmp_path, index=False)


def test_context_evidence_binds_file_identity_to_requested_symbol(tmp_path):
    path = context_output_path("SOL", "funding", file_format="csv", context_dir=tmp_path)
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "symbol": ["ETHUSDT"],
            "funding_rate": [0.01],
            "mark_price": [100.0],
        }
    ).to_csv(path, index=False)

    evidence = futures_context_evidence("SOL", tmp_path)

    assert evidence["funding"]["status"] == "FAIL"
    assert "symbol mismatch" in evidence["funding"]["validation_errors"][0]


def test_context_conflicting_duplicates_are_rejected():
    existing = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "symbol": ["SOLUSDT"],
            "funding_rate": [0.01],
            "mark_price": [100.0],
        }
    )
    fetched = existing.copy()
    fetched.loc[0, "funding_rate"] = 0.02

    with pytest.raises(ValueError, match="conflicting duplicate"):
        merge_context_frames(existing, fetched, "funding", expected_symbol="SOL")


def test_context_update_does_not_write_when_existing_timestamp_is_invalid(tmp_path, monkeypatch):
    path = context_output_path("SOL", "funding", context_dir=tmp_path)
    pd.DataFrame(
        {
            "timestamp": ["not-a-timestamp"],
            "symbol": ["SOLUSDT"],
            "funding_rate": [0.01],
            "mark_price": [100.0],
        }
    ).to_parquet(path, index=False)
    monkeypatch.setattr(
        "data.update_futures_context.fetch_funding_rows",
        lambda *args, **kwargs: pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-01-01")],
                "symbol": ["SOLUSDT"],
                "funding_rate": [0.02],
                "mark_price": [101.0],
            }
        ),
    )

    report = update_context("SOL", "funding", context_dir=tmp_path)

    assert report["validation_errors"]
    assert report["written"] == []
    assert "timestamp" in pd.read_parquet(path).columns


def test_runtime_merge_recomputes_flow_fields_for_rest_only_rows():
    fetcher = object.__new__(DataFetcher)
    # _merge_candles records closed-candle receipts against the configured timeframe.
    fetcher.config = BotConfig(timeframe="1h")
    fetcher._candles_lock = Lock()
    fetcher._skew_max_bps = 0.0
    fetcher._skew_events = 0
    fetcher._last_skew_bps = 0.0
    fetcher._last_skew_ts = None
    fetcher.candles = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [10.0, 12.0],
            "taker_buy_volume": [6.0, 7.0],
            "delta_volume": [2.0, 2.0],
            "taker_sell_volume": [4.0, 5.0],
        },
        index=pd.date_range("2026-01-01", periods=2, freq="1h"),
    )
    incoming = pd.DataFrame(
        {
            "open": [101.0, 102.0],
            "high": [102.0, 103.0],
            "low": [100.0, 101.0],
            "close": [101.5, 102.5],
            "volume": [12.0, 14.0],
            "taker_buy_volume": [7.0, 9.0],
        },
        index=pd.date_range("2026-01-01 01:00:00", periods=2, freq="1h"),
    )

    merged = fetcher._merge_candles(incoming)

    assert merged.loc[pd.Timestamp("2026-01-01 02:00:00"), "delta_volume"] == pytest.approx(4.0)
    assert merged.loc[pd.Timestamp("2026-01-01 02:00:00"), "taker_sell_volume"] == pytest.approx(5.0)


def test_runtime_merge_rejects_malformed_overlapping_ohlcv():
    fetcher = object.__new__(DataFetcher)
    fetcher._candles_lock = Lock()
    fetcher._skew_max_bps = 0.0
    fetcher._skew_events = 0
    fetcher._last_skew_bps = 0.0
    fetcher._last_skew_ts = None
    fetcher.candles = pd.DataFrame(
        {
            "open": [100.0],
            "high": [105.0],
            "low": [95.0],
            "close": [102.0],
            "volume": [10.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-01")]),
    )
    incoming = pd.DataFrame(
        {
            "open": [100.0],
            "high": ["bad"],
            "low": [95.0],
            "close": [102.0],
            "volume": [10.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-01")]),
    )

    with pytest.raises(ValueError, match="invalid OHLCV"):
        fetcher._merge_candles(incoming)


def test_non_finite_context_values_fail_validation():
    frame = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "symbol": ["SOLUSDT"],
            "funding_rate": [float("inf")],
            "mark_price": [100.0],
        }
    )

    assert "funding_rate contains non-finite values" in validate_context_frame(frame, "funding")


def test_context_loader_normalizes_offset_timestamps(tmp_path):
    path = context_output_path("SOL", "funding", file_format="csv", context_dir=tmp_path)
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01T03:00:00+03:00"],
            "symbol": ["SOLUSDT"],
            "funding_rate": [0.01],
            "mark_price": [100.0],
        }
    ).to_csv(path, index=False)

    loaded = load_futures_context("SOL", "funding", context_dir=tmp_path, index=False)

    assert loaded["timestamp"].iloc[0] == pd.Timestamp("2026-01-01T00:00:00")


def test_non_strict_context_read_keeps_invalid_rows_for_audit(tmp_path):
    path = context_output_path("SOL", "funding", file_format="csv", context_dir=tmp_path)
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z", "not-a-timestamp"],
            "symbol": ["SOLUSDT", "SOLUSDT"],
            "funding_rate": [0.01, float("inf")],
            "mark_price": [100.0, 100.0],
        }
    ).to_csv(path, index=False)

    loaded = read_context_table(path, "funding", strict=False)

    assert len(loaded) == 2
    assert validate_context_frame(loaded, "funding")


def test_context_quality_audit_reports_invalid_rows_without_joining(tmp_path):
    path = context_output_path("SOL", "funding", file_format="csv", context_dir=tmp_path)
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z", "not-a-timestamp"],
            "symbol": ["SOLUSDT", "SOLUSDT"],
            "funding_rate": [0.01, float("inf")],
            "mark_price": [100.0, 100.0],
        }
    ).to_csv(path, index=False)
    features = pd.DataFrame(
        {"feature": [1.0]}, index=pd.DatetimeIndex(["2026-01-01T00:00:00"])
    )
    checks = []

    joined, report = _futures_context_section(
        "SOL", features, tmp_path, "1h", pd.Timestamp("2026-01-01T02:00:00"), checks
    )

    assert joined.equals(features)
    assert report["contexts"]["funding"]["validation_errors"]
    assert report["feature_join_readiness"]["status"] == "FAIL"


def test_historical_quality_audit_reports_ohlc_invariant_violation(tmp_path):
    path = tmp_path / "SOLUSDT_1h.parquet"
    frame = _historical_frame(["2026-01-01T00:00:00Z"])
    frame.loc[0, "high"] = 90.0
    frame.to_parquet(path, index=False)
    checks = []

    _historical_section("SOL", tmp_path, "1h", pd.Timestamp("2026-01-01T02:00:00"), checks)

    invariant = [check for check in checks if check.name == "canonical_value_invariants"]
    assert invariant and invariant[0].status == "FAIL"


def test_non_strict_aggtrade_read_keeps_invalid_rows_for_audit(tmp_path):
    path = tmp_path / "SOLUSDT_aggtrades_1h.parquet"
    bars = _aggtrade_bars()
    broken = bars.copy()
    broken["timestamp"] = ["not-a-timestamp"]
    broken.to_parquet(path, index=False)

    loaded = read_aggtrade_table(path, symbol="SOL", strict=False)

    assert len(loaded) == 1
    assert validate_aggtrade_frame(loaded, expected_symbol="SOL")


def test_features_accept_offset_aware_index():
    frame = pd.DataFrame(
        {"value": [1.0]},
        index=pd.DatetimeIndex(["2026-01-01T00:00:00Z"]),
    )

    normalized = _ensure_index(frame)

    assert normalized.index[0] == pd.Timestamp("2026-01-01T00:00:00")
    assert normalized.index.tz is None


def test_malformed_context_fetch_is_reported(monkeypatch, tmp_path):
    def fail_fetch(*args, **kwargs):
        raise ValueError("malformed payload")

    monkeypatch.setattr("data.update_futures_context.fetch_premium_index_rows", fail_fetch)

    report = update_context("SOL", "premium_index", context_dir=tmp_path, dry_run=True)

    assert report["validation_errors"] == ["fetch failed: ValueError"]
    assert report["written"] == []


def test_context_timeframe_is_whitelisted():
    with pytest.raises(ValueError, match="unsupported timeframe"):
        _timeframe_delta("7h")
    assert _timeframe_delta("1w").days == 7
