# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.data_feature_quality_audit import build_report, freshness_report  # noqa: E402
from data.futures_context import (  # noqa: E402
    atomic_write_context,
    context_output_path,
    normalize_funding_response,
    normalize_premium_index_response,
    normalize_price_kline_response,
)


def _canonical_df(n: int = 260, start: str = "2026-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="1h")
    close = np.linspace(100.0, 120.0, n)
    volume = np.linspace(100.0, 200.0, n)
    taker_ratio = 0.55 + np.sin(np.arange(n) / 10.0) * 0.05
    taker_buy = volume * taker_ratio
    quote_volume = volume * close
    taker_buy_quote = quote_volume * taker_ratio
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
            "num_trades": np.linspace(50, 120, n),
            "taker_buy_volume": taker_buy,
            "taker_sell_volume": volume - taker_buy,
            "taker_buy_quote_volume": taker_buy_quote,
            "taker_sell_quote_volume": quote_volume - taker_buy_quote,
            "taker_buy_ratio": taker_ratio,
            "delta_volume": taker_buy - (volume - taker_buy),
            "delta_ratio": (taker_buy - (volume - taker_buy)) / volume,
        }
    )


def _write_context(context_dir: Path, timestamps: pd.Series) -> None:
    funding_rows = [
        {
            "symbol": "SOLUSDT",
            "fundingRate": "0.0001",
            "fundingTime": int(pd.Timestamp(ts).timestamp() * 1000),
            "markPrice": "100.0",
        }
        for ts in timestamps.iloc[::8]
    ]
    atomic_write_context(normalize_funding_response(funding_rows), context_dir / "SOLUSDT_funding.parquet")
    premium_rows = [
        [
            int(pd.Timestamp(ts).timestamp() * 1000),
            "0.00005",
            "0.00015",
            "-0.00002",
            "0.00008",
            int(pd.Timestamp(ts).timestamp() * 1000) + 899_999,
            "0",
        ]
        for ts in timestamps
    ]
    atomic_write_context(
        normalize_premium_index_response(premium_rows, symbol="SOL"),
        context_output_path("SOL", "premium_index", context_dir=context_dir),
    )
    price_rows = [
        [
            int(pd.Timestamp(ts).timestamp() * 1000),
            "100.0",
            "101.0",
            "99.0",
            "100.5",
            "0",
            int(pd.Timestamp(ts).timestamp() * 1000) + 899_999,
            "0",
            1,
            "0",
            "0",
            "0",
        ]
        for ts in timestamps
    ]
    for context in ("mark_price", "index_price"):
        atomic_write_context(
            normalize_price_kline_response(price_rows, symbol="SOL"),
            context_output_path("SOL", context, context_dir=context_dir),
        )

def test_freshness_report_passes_recent_last_closed_bar():
    report = freshness_report(
        pd.Timestamp("2026-01-01 00:00:00"),
        now=pd.Timestamp("2026-01-01 01:15:00", tz="UTC"),
    )

    assert report["status"] == "PASS"
    assert report["age_bars"] == 0


def test_freshness_report_fails_very_stale_data():
    report = freshness_report(
        pd.Timestamp("2026-01-01 00:00:00"),
        now=pd.Timestamp("2026-01-03 00:00:00", tz="UTC"),
    )

    assert report["status"] == "FAIL"
    assert report["warning"] == "DATA_TOO_STALE"


def test_data_feature_quality_report_passes_clean_tmp_dataset(tmp_path):
    data_dir = tmp_path / "historical"
    context_dir = tmp_path / "futures_context"
    microstructure_dir = tmp_path / "microstructure"
    data_dir.mkdir()
    context_dir.mkdir()
    microstructure_dir.mkdir()
    df = _canonical_df()
    df.to_parquet(data_dir / "SOLUSDT_1h.parquet", index=False)
    _write_context(context_dir, df["timestamp"])

    report = build_report(
        symbol="SOL",
        data_dir=data_dir,
        context_dir=context_dir,
        microstructure_dir=microstructure_dir,
        now=pd.Timestamp(df["timestamp"].iloc[-1]) + pd.Timedelta(hours=1, minutes=30),
    )

    assert report["research_only"] is True
    assert report["strategy_candidate_generation"] is False
    assert report["scorecard"]["status"] != "FAIL"
    assert report["historical"]["rows"] == len(df)
    assert report["features"]["status"] == "PASS"


def test_data_feature_quality_report_flags_duplicate_timestamps(tmp_path):
    data_dir = tmp_path / "historical"
    context_dir = tmp_path / "futures_context"
    microstructure_dir = tmp_path / "microstructure"
    data_dir.mkdir()
    context_dir.mkdir()
    microstructure_dir.mkdir()
    df = _canonical_df()
    df.loc[len(df)] = df.iloc[-1]
    df.to_parquet(data_dir / "SOLUSDT_1h.parquet", index=False)
    _write_context(context_dir, df["timestamp"].drop_duplicates())

    report = build_report(
        symbol="SOL",
        data_dir=data_dir,
        context_dir=context_dir,
        microstructure_dir=microstructure_dir,
        now=pd.Timestamp(df["timestamp"].iloc[-1]) + pd.Timedelta(minutes=30),
    )

    assert any(
        check["name"] == "duplicate_timestamps" and check["status"] == "FAIL"
        for check in report["checks"]
    )
