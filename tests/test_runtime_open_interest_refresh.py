from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pandas as pd

from live_trading.core.config import BotConfig
from live_trading.core.data_fetcher import DataFetcher
from live_trading.core.research_context import add_open_interest_context


class _OIExchange:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    async def fapiDataGetOpenInterestHist(self, params):
        self.calls.append(params)
        return self.rows


def _config(tmp_path):
    return BotConfig(
        symbol="SOL/USDT",
        timeframe="5m",
        research_paper_enabled=True,
        research_open_interest_runtime_root=str(tmp_path),
        research_open_interest_refresh_seconds=1,
    )


def test_runtime_oi_refresh_populates_tail_and_status(tmp_path):
    now = pd.Timestamp(datetime.now(timezone.utc)).floor("5min") - pd.Timedelta(minutes=5)
    exchange = _OIExchange(
        [
            {
                "timestamp": int(now.timestamp() * 1000),
                "sumOpenInterest": "123.4",
                "sumOpenInterestValue": "456.7",
            }
        ]
    )
    fetcher = DataFetcher(exchange, _config(tmp_path))

    asyncio.run(fetcher.refresh_open_interest(force=True))

    assert exchange.calls[0]["symbol"] == "SOLUSDT"
    assert exchange.calls[0]["period"] == "5m"
    assert fetcher.get_research_open_interest_context().iloc[-1]["sum_open_interest"] == 123.4
    status = fetcher.get_status()
    assert status["open_interest_ready"] is True
    assert status["open_interest_rows"] == 1
    assert (tmp_path / "SOLUSDT_open_interest_5m.parquet").exists()


def test_runtime_oi_is_preferred_over_stale_research_archive(tmp_path):
    candle = (
        pd.Timestamp(datetime.now(timezone.utc)).floor("5min")
        - pd.Timedelta(minutes=5)
    ).tz_localize(None)
    runtime = pd.DataFrame(
        {"sum_open_interest": [200.0]},
        index=pd.DatetimeIndex([candle], name="timestamp"),
    )
    archive = pd.DataFrame(
        {"timestamp": [candle], "sum_open_interest": [100.0]}
    )
    archive.to_parquet(tmp_path / "SOLUSDT_open_interest_5m.parquet", index=False)
    frame = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex([candle]))

    enriched = add_open_interest_context(
        frame,
        "SOL",
        timeframe="5m",
        futures_dir=tmp_path,
        runtime_open_interest=runtime,
    )

    assert enriched.loc[candle, "oi_level"] == 200.0
    assert bool(enriched.loc[candle, "open_interest_ready"]) is True


def test_missing_oi_method_does_not_fabricate_readiness(tmp_path):
    fetcher = DataFetcher(object(), _config(tmp_path))
    asyncio.run(fetcher.refresh_open_interest(force=True))

    status = fetcher.get_status()
    assert status["open_interest_ready"] is False
    assert status["open_interest_refresh"]["failures"] == 1
