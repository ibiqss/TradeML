# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.futures_context import (  # noqa: E402
    atomic_write_context,
    coverage_report,
    normalize_funding_response,
    normalize_premium_index_response,
    normalize_price_kline_response,
    read_context_table,
)
from data.update_futures_context import update_all, update_context  # noqa: E402


def test_funding_raw_response_normalizes():
    df = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0001",
                "fundingTime": 1700000000000,
                "markPrice": "100.5",
            }
        ]
    )

    assert list(df.columns) == ["timestamp", "symbol", "funding_rate", "mark_price"]
    assert df["symbol"].iloc[0] == "SOLUSDT"
    assert df["funding_rate"].iloc[0] == pytest.approx(0.0001)


def test_premium_index_raw_response_normalizes():
    df = normalize_premium_index_response(
        [
            [
                1700000000000,
                "0.00010",
                "0.00020",
                "-0.00005",
                "0.00015",
                1700000899999,
                "0",
            ]
        ],
        symbol="SOL",
    )

    assert list(df.columns) == [
        "timestamp",
        "symbol",
        "premium_index_open",
        "premium_index_high",
        "premium_index_low",
        "premium_index_close",
    ]
    assert df["symbol"].iloc[0] == "SOLUSDT"
    assert df["premium_index_close"].iloc[0] == pytest.approx(0.00015)


def test_price_kline_raw_response_normalizes():
    df = normalize_price_kline_response(
        [
            [
                1700000000000,
                "100.0",
                "101.0",
                "99.0",
                "100.5",
                "0",
                1700000899999,
                "0",
                1,
                "0",
                "0",
                "0",
            ]
        ],
        symbol="SOL",
    )

    assert list(df.columns) == ["timestamp", "symbol", "open", "high", "low", "close"]
    assert df["symbol"].iloc[0] == "SOLUSDT"
    assert df["close"].iloc[0] == pytest.approx(100.5)


def test_atomic_parquet_write_roundtrip(tmp_path):
    df = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0002",
                "fundingTime": 1700000000000,
                "markPrice": "101.0",
            }
        ]
    )
    path = tmp_path / "SOLUSDT_funding.parquet"

    atomic_write_context(df, path)
    loaded = read_context_table(path, "funding")

    assert len(loaded) == 1
    assert loaded["funding_rate"].iloc[0] == pytest.approx(0.0002)


def test_update_context_dry_run_does_not_write(monkeypatch, tmp_path):
    fetched = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0002",
                "fundingTime": 1700000000000,
                "markPrice": "101.0",
            }
        ]
    )
    writes = []

    monkeypatch.setattr("data.update_futures_context.fetch_funding_rows", lambda *args, **kwargs: fetched)
    monkeypatch.setattr("data.update_futures_context.atomic_write_context", lambda *args, **kwargs: writes.append(args))

    report = update_context("SOL", "funding", dry_run=True, context_dir=tmp_path)

    assert report["fetched_rows"] == 1
    assert report["merged_rows"] == 1
    assert writes == []
    assert not (tmp_path / "SOLUSDT_funding.parquet").exists()


def test_update_context_premium_dry_run_does_not_write(monkeypatch, tmp_path):
    fetched = normalize_premium_index_response(
        [[1700000000000, "0.00010", "0.00020", "-0.00005", "0.00015", 1700000899999, "0"]],
        symbol="SOL",
    )
    writes = []

    monkeypatch.setattr("data.update_futures_context.fetch_premium_index_rows", lambda *args, **kwargs: fetched)
    monkeypatch.setattr("data.update_futures_context.atomic_write_context", lambda *args, **kwargs: writes.append(args))

    report = update_context("SOL", "premium_index", dry_run=True, context_dir=tmp_path)

    assert report["fetched_rows"] == 1
    assert report["merged_rows"] == 1
    assert writes == []
    assert not (tmp_path / "SOLUSDT_premium_index_1h.parquet").exists()


def test_update_context_mark_price_dry_run_does_not_write(monkeypatch, tmp_path):
    fetched = normalize_price_kline_response(
        [[1700000000000, "100.0", "101.0", "99.0", "100.5", "0", 1700000899999, "0", 1, "0", "0", "0"]],
        symbol="SOL",
    )
    writes = []

    monkeypatch.setattr("data.update_futures_context.fetch_price_kline_rows", lambda *args, **kwargs: fetched)
    monkeypatch.setattr("data.update_futures_context.atomic_write_context", lambda *args, **kwargs: writes.append(args))

    report = update_context("SOL", "mark_price", dry_run=True, context_dir=tmp_path)

    assert report["fetched_rows"] == 1
    assert report["merged_rows"] == 1
    assert writes == []
    assert not (tmp_path / "SOLUSDT_mark_price_1h.parquet").exists()


def test_update_all_defaults_to_long_history_contexts(monkeypatch, tmp_path):
    calls = []

    def fake_update_context(symbol, context, **kwargs):
        calls.append(context)
        return {
            "symbol": "SOLUSDT",
            "context": context,
            "validation_errors": [],
        }

    monkeypatch.setattr("data.update_futures_context.update_context", fake_update_context)

    update_all("SOL", context="all", dry_run=True, context_dir=tmp_path)

    assert calls == ["funding", "premium_index", "mark_price", "index_price"]


def test_update_context_full_ignores_existing(monkeypatch, tmp_path):
    existing = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0001",
                "fundingTime": 1600000000000,
                "markPrice": "90.0",
            }
        ]
    )
    atomic_write_context(existing, tmp_path / "SOLUSDT_funding.parquet")
    fetched = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0002",
                "fundingTime": 1700000000000,
                "markPrice": "101.0",
            }
        ]
    )

    monkeypatch.setattr("data.update_futures_context.fetch_funding_rows", lambda *args, **kwargs: fetched)

    report = update_context("SOL", "funding", dry_run=True, full=True, context_dir=tmp_path)

    assert report["existing_rows"] == 0
    assert report["merged_rows"] == 1


def test_unsupported_short_window_contexts_are_rejected():
    with pytest.raises(ValueError):
        coverage_report(pd.DataFrame(), "open_interest")
