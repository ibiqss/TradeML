import json
import os
import time

import pandas as pd

from data.stream_archive import StreamArchiveWriter
from live_trading.core.config import BotConfig
from live_trading.core.data_fetcher import DataFetcher


def test_closed_candle_archive_is_durable_and_scoped(tmp_path):
    writer = StreamArchiveWriter(tmp_path)
    path = writer.append_closed_candle(
        symbol="SOL/USDT",
        timeframe="5m",
        candle_time="2026-08-12T00:00:00+00:00",
        row={"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0},
    )
    assert path.exists()
    assert "candles" in path.parts
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["payload"]["symbol"] == "SOL/USDT"
    assert record["payload"]["timeframe"] == "5m"
    assert record["payload"]["row"]["close"] == 100.5


def test_data_fetcher_loads_closed_candle_archive_with_timezone_filter(tmp_path):
    writer = StreamArchiveWriter(tmp_path)
    for stamp, close in (
        ("2026-08-12T00:00:00+00:00", 100.5),
        ("2026-08-12T00:05:00+00:00", 101.5),
    ):
        writer.append_closed_candle(
            symbol="SOL/USDT",
            timeframe="5m",
            candle_time=stamp,
            row={
                "open": close - 1,
                "high": close + 1,
                "low": close - 2,
                "close": close,
                "volume": 10.0,
            },
        )
    config = BotConfig(
        symbol="SOL/USDT",
        timeframe="5m",
        stream_archive_enabled=True,
        stream_archive_root=str(tmp_path),
    )
    fetcher = DataFetcher(object(), config)

    frame = fetcher.load_closed_candle_archive(
        since=pd.Timestamp("2026-08-12T00:05:00+00:00")
    )

    assert list(frame.index) == [pd.Timestamp("2026-08-12T00:05:00")]
    assert frame.iloc[0]["close"] == 101.5


def test_force_order_archive_is_symbol_scoped_and_deduplicable(tmp_path):
    writer = StreamArchiveWriter(
        tmp_path,
        retention_days_by_stream={"forceOrder": 400},
    )
    payload = {
        "e": "forceOrder",
        "E": 1_786_656_000_000,
        "o": {"s": "SOLUSDT", "S": "SELL", "q": "10", "ap": "150"},
    }
    first = writer.append("forceOrder", payload, durable=True)
    second = writer.append("forceOrder", payload, durable=True)

    assert first == second
    assert first.parent.name == "SOLUSDT"
    records = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
    assert records[0]["event_id"] == records[1]["event_id"]
    assert writer.health()["retention_days_by_stream"]["forceOrder"] == 400


def test_append_unique_prevents_worker_collector_duplicate(tmp_path):
    writer = StreamArchiveWriter(tmp_path, retention_days_by_stream={"forceOrder": 400})
    payload = {
        "e": "forceOrder",
        "E": 1_786_656_000_000,
        "o": {"s": "SOLUSDT", "S": "SELL", "q": "10", "ap": "150"},
    }
    path = writer.append_unique("forceOrder", payload, durable=True)
    writer.append_unique("forceOrder", payload, durable=True)

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert writer.health()["write_counts"]["forceOrder"] == 1


def test_append_unique_normalizes_all_market_wrapper_fields(tmp_path):
    writer = StreamArchiveWriter(tmp_path, retention_days_by_stream={"forceOrder": 400})
    worker_payload = {
        "e": "forceOrder",
        "E": 1_786_656_000_000,
        "o": {"s": "SOLUSDT", "S": "SELL", "q": "10", "ap": "150", "T": 1_786_656_000_000},
    }
    all_market_payload = {
        **worker_payload,
        "ps": "SOLUSDT",
        "st": 1,
    }
    path = writer.append_unique("forceOrder", worker_payload, durable=True)
    writer.append_unique("forceOrder", all_market_payload, durable=True)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_append_unique_sees_event_written_by_another_process_writer(tmp_path):
    first = StreamArchiveWriter(tmp_path, retention_days_by_stream={"forceOrder": 400})
    second = StreamArchiveWriter(tmp_path, retention_days_by_stream={"forceOrder": 400})
    payload = {
        "e": "forceOrder",
        "E": 1_786_656_000_000,
        "o": {"s": "SOLUSDT", "S": "SELL", "q": "10", "ap": "150"},
    }
    path = first.append_unique("forceOrder", payload, durable=True)
    second.append_unique("forceOrder", payload, durable=True)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_stream_specific_retention_keeps_sparse_force_orders(tmp_path):
    old_force = tmp_path / "forceOrder" / "SOLUSDT" / "2026-01-01.jsonl"
    old_trade = tmp_path / "aggTrade" / "SOLUSDT" / "2026-01-01.jsonl"
    old_force.parent.mkdir(parents=True)
    old_trade.parent.mkdir(parents=True)
    old_force.write_text("{}\n", encoding="utf-8")
    old_trade.write_text("{}\n", encoding="utf-8")
    hundred_days_ago = time.time() - 100 * 24 * 3600
    os.utime(old_force, (hundred_days_ago, hundred_days_ago))
    os.utime(old_trade, (hundred_days_ago, hundred_days_ago))

    writer = StreamArchiveWriter(
        tmp_path,
        retention_days=30,
        retention_days_by_stream={"forceOrder": 400},
    )
    writer.append(
        "forceOrder",
        {
            "e": "forceOrder",
            "E": 1_786_656_000_000,
            "o": {"s": "SOLUSDT", "S": "SELL", "q": "1", "ap": "150"},
        },
    )

    assert old_force.exists()
    assert not old_trade.exists()


def test_data_fetcher_restores_compact_flow_bars_without_raw_trades(tmp_path):
    writer = StreamArchiveWriter(tmp_path)
    writer.append_flow_bar(
        market="perp",
        symbol="SOLUSDT",
        timeframe="5m",
        bar_timestamp="2026-08-20T12:00:00",
        row={
            "agg_trade_count": 10,
            "agg_trade_quote_volume": 100_000,
            "agg_delta_quote_volume": -20_000,
            "agg_delta_ratio": -0.2,
            "agg_large_buy_quote_10k": 10_000,
            "agg_large_sell_quote_10k": 30_000,
            "agg_large_buy_quote_50k": 0,
            "agg_large_sell_quote_50k": 0,
            "agg_max_trade_quote": 30_000,
        },
    )
    config = BotConfig(
        symbol="SOL/USDT",
        timeframe="5m",
        stream_archive_enabled=True,
        stream_archive_root=str(tmp_path),
        stream_archive_raw_trade_enabled=False,
    )
    fetcher = DataFetcher(object(), config)

    restored = fetcher.get_research_flow_context()["perp"]
    assert list(restored.index) == [pd.Timestamp("2026-08-20T12:00:00")]
    assert restored.iloc[0]["agg_delta_quote_volume"] == -20_000

    fetcher._handle_ws_message(
        json.dumps(
            {
                "stream": "solusdt@trade",
                "data": {
                    "e": "trade",
                    "E": 1_776_656_000_000,
                    "T": 1_776_656_000_000,
                    "s": "SOLUSDT",
                    "p": "100",
                    "q": "1",
                    "m": False,
                },
            }
        )
    )
    assert not list(tmp_path.glob("aggTrade/**/*.jsonl"))


def test_compact_depth_bar_is_durable_and_symbol_scoped(tmp_path):
    writer = StreamArchiveWriter(tmp_path)
    path = writer.append_depth_bar(
        symbol="SOLUSDT",
        timeframe="5m",
        bar_timestamp="2026-08-20T12:00:00",
        row={"depth_snapshot_count": 100, "depth_imbalance_mean": 0.1},
    )

    assert path.parts[-4:-1] == ("depth", "SOLUSDT", "5m")
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["payload"]["source_quality"] == "BINANCE_PARTIAL_TOP20_DEPTH_STREAM"


def test_candle_close_persists_completed_depth_diagnostics(tmp_path):
    config = BotConfig(
        symbol="SOL/USDT",
        timeframe="5m",
        stream_archive_enabled=True,
        stream_archive_root=str(tmp_path),
    )
    fetcher = DataFetcher(object(), config)
    depth_time = int(pd.Timestamp("2026-08-20T12:01:00Z").timestamp() * 1000)
    fetcher._handle_ws_message(
        json.dumps(
            {
                "stream": "solusdt@depth20@100ms",
                "data": {
                    "e": "depthUpdate",
                    "E": depth_time,
                    "b": [["99.99", "20"]],
                    "a": [["100.01", "10"]],
                },
            }
        )
    )
    candle_time = int(pd.Timestamp("2026-08-20T12:00:00Z").timestamp() * 1000)
    fetcher._handle_ws_message(
        json.dumps(
            {
                "stream": "solusdt@kline_5m",
                "data": {
                    "e": "kline",
                    "E": candle_time + 300_000,
                    "k": {
                        "t": candle_time,
                        "o": "100",
                        "h": "101",
                        "l": "99",
                        "c": "100.5",
                        "v": "10",
                        "V": "6",
                        "x": True,
                    },
                },
            }
        )
    )

    paths = list((tmp_path / "depth" / "SOLUSDT" / "5m").glob("*.jsonl"))
    assert len(paths) == 1
    record = json.loads(paths[0].read_text(encoding="utf-8").splitlines()[0])
    assert record["payload"]["row"]["depth_snapshot_count"] == 1.0
