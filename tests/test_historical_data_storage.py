# -*- coding: utf-8 -*-

from pathlib import Path
import uuid

import pandas as pd
import pytest

from data.historical_loader import load_historical_ohlcv, resolve_historical_path
from data.update_historical import (
    OUTPUT_COLUMNS,
    _atomic_write_parquet,
    _normalize_frame,
    _raw_to_frame,
    _validate_frame,
    update_symbol,
)


pytestmark = pytest.mark.unit


ROOT = Path(__file__).parent.parent


def _tmp_dir(name: str) -> Path:
    path = ROOT / ".test_artifacts" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _raw_kline(ts_ms: int = 1700002800000) -> list:
    return [
        ts_ms,
        "100.0",
        "105.0",
        "95.0",
        "102.0",
        "10.0",
        ts_ms + 3599999,
        "1000.0",
        42,
        "6.0",
        "610.0",
        "0",
    ]


def test_raw_klines_create_canonical_taker_delta_schema():
    df = _raw_to_frame([_raw_kline()])

    assert list(df.columns) == OUTPUT_COLUMNS
    row = df.iloc[0]
    assert row["quote_volume"] == pytest.approx(1000.0)
    assert row["num_trades"] == pytest.approx(42)
    assert row["taker_sell_volume"] == pytest.approx(4.0)
    assert row["taker_sell_quote_volume"] == pytest.approx(390.0)
    assert row["taker_buy_ratio"] == pytest.approx(0.6)
    assert row["delta_volume"] == pytest.approx(2.0)
    assert row["delta_ratio"] == pytest.approx(0.2)


def test_validation_rejects_bad_delta_and_taker_ratio():
    df = _raw_to_frame([_raw_kline()])
    df.loc[0, "taker_buy_ratio"] = 1.2
    df.loc[0, "delta_ratio"] = -1.2

    errors = _validate_frame(df, "1h")

    assert "taker_buy_ratio outside [0, 1]" in errors
    assert "delta_ratio outside [-1, 1]" in errors


def test_parquet_atomic_write_roundtrip():
    tmp_path = _tmp_dir("parquet_roundtrip")
    df = _raw_to_frame([_raw_kline()])
    path = tmp_path / "SOLUSDT_1h.parquet"

    _atomic_write_parquet(df, path)
    loaded = pd.read_parquet(path)

    assert len(loaded) == 1
    assert loaded["delta_ratio"].iloc[0] == pytest.approx(0.2)


def test_loader_prefers_parquet_over_csv():
    tmp_path = _tmp_dir("loader_prefer_parquet")
    csv_df = _raw_to_frame([_raw_kline()])
    parquet_df = csv_df.copy()
    parquet_df.loc[0, "close"] = 103.0

    csv_df.to_csv(tmp_path / "SOLUSDT_1h.csv", index=False)
    parquet_df.to_parquet(tmp_path / "SOLUSDT_1h.parquet", index=False)

    assert resolve_historical_path("SOL", tmp_path).suffix == ".parquet"
    loaded = load_historical_ohlcv("SOL", tmp_path, index=True)

    assert loaded["close"].iloc[0] == pytest.approx(103.0)


def test_legacy_csv_normalization_derives_basic_ratios():
    legacy = pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00"],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [10.0],
            "taker_buy_volume": [7.0],
        }
    )

    normalized = _normalize_frame(legacy)

    assert normalized["taker_sell_volume"].iloc[0] == pytest.approx(3.0)
    assert normalized["taker_buy_ratio"].iloc[0] == pytest.approx(0.7)
    assert normalized["delta_ratio"].iloc[0] == pytest.approx(0.4)


def test_timestamp_normalization_converts_offsets_to_utc_naive():
    rows = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T03:00:00+03:00"],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [10.0],
            "quote_volume": [1000.0],
            "num_trades": [5],
            "taker_buy_volume": [7.0],
            "taker_buy_quote_volume": [700.0],
        }
    )

    normalized = _normalize_frame(rows)

    assert normalized["timestamp"].iloc[0] == pd.Timestamp("2026-01-01T00:00:00")
    assert normalized["timestamp"].dt.tz is None


def test_update_symbol_dry_run_does_not_write_outputs(monkeypatch, tmp_path):
    existing = _raw_to_frame([_raw_kline(1700000000000)])
    fetched = [_raw_kline(1700003600000)]
    writes = []

    monkeypatch.setattr(
        "data.update_historical._output_path",
        lambda symbol, timeframe, fmt: tmp_path / f"{symbol.upper()}USDT_{timeframe}.{fmt}",
    )
    monkeypatch.setattr("data.update_historical._read_existing_for_update", lambda *args, **kwargs: existing)
    monkeypatch.setattr("data.update_historical._last_closed_open_ms", lambda timeframe: 1700003600000)
    monkeypatch.setattr("data.update_historical._fetch_raw_klines", lambda *args, **kwargs: fetched)
    monkeypatch.setattr("data.update_historical._write_outputs", lambda *args, **kwargs: writes.append(args) or [])

    result = update_symbol("SOL", timeframe="1h", dry_run=True)

    assert result is not None
    assert len(result) == 2
    assert writes == []
