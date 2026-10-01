# -*- coding: utf-8 -*-

from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

from data.microstructure import (  # noqa: E402
    aggtrade_output_path,
    aggtrade_partition_path,
    atomic_write_parquet,
    read_aggtrade_table,
)
from data.rebuild_aggtrade_timeframe import rebuild_aggtrade_timeframe  # noqa: E402


def _bars(timestamp: str, *, timeframe: str) -> pd.DataFrame:
    times = pd.date_range(timestamp, periods=12 if timeframe == "5m" else 1, freq="5min")
    count = 1
    return pd.DataFrame(
        {
            "timestamp": times,
            "symbol": "SOLUSDT",
            "agg_trade_count": count,
            "agg_trade_volume": 1.0,
            "agg_trade_quote_volume": 100.0,
            "agg_taker_buy_volume": 0.6,
            "agg_taker_buy_quote_volume": 60.0,
            "agg_taker_sell_volume": 0.4,
            "agg_taker_sell_quote_volume": 40.0,
            "agg_delta_volume": 0.2,
            "agg_delta_quote_volume": 20.0,
            "agg_delta_ratio": 0.2,
            "agg_large_trade_count_10k": 0,
            "agg_large_buy_quote_10k": 0.0,
            "agg_large_sell_quote_10k": 0.0,
            "agg_large_delta_quote_10k": 0.0,
            "agg_large_trade_count_50k": 0,
            "agg_large_buy_quote_50k": 0.0,
            "agg_large_sell_quote_50k": 0.0,
            "agg_large_delta_quote_50k": 0.0,
            "agg_max_trade_quote": 100.0,
            "agg_avg_trade_quote": 100.0,
            "agg_buyer_maker_trade_ratio": 0.4,
        }
    )


def test_rebuild_preserves_target_partitions_outside_source_window(tmp_path: Path):
    old = _bars("2025-01-01", timeframe="1h").head(1)
    atomic_write_parquet(
        old,
        aggtrade_partition_path("SOL", "2025-01-01", timeframe="1h", context_dir=tmp_path),
    )
    recent_5m = _bars("2026-01-01", timeframe="5m")
    atomic_write_parquet(
        recent_5m,
        aggtrade_output_path("SOL", timeframe="5m", context_dir=tmp_path),
    )

    report = rebuild_aggtrade_timeframe(
        "SOL", market="futures", context_dir=tmp_path
    )

    canonical = read_aggtrade_table(
        aggtrade_output_path("SOL", timeframe="1h", context_dir=tmp_path), symbol="SOL"
    )
    assert len(canonical) == 2
    assert report["coverage"]["start"].startswith("2025-01-01")
