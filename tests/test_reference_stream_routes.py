import json
from types import SimpleNamespace
import pytest
from live_trading.core.data_fetcher import DataFetcher


def fetcher():
    obj=DataFetcher.__new__(DataFetcher)
    obj.config=SimpleNamespace(symbol="BTC/USDT",timeframe="1h",ml_shadow_strategy="three_reference_shadow")
    return obj


def test_reference_uses_market_route_and_aggregate_events():
    url=fetcher()._build_ws_url()
    assert url.startswith("wss://fstream.binance.com/market/stream?")
    assert "btcusdt@aggTrade" in url
    assert "btcusdt@trade" not in url
    assert "btcusdt@kline_1h" in url
    assert "@forceOrder" not in url


def test_wrong_raw_trade_feed_rejected():
    with pytest.raises(RuntimeError,match="requires aggTrade"):
        fetcher()._handle_ws_message(json.dumps(dict(e="trade",p="100",q="1")))


def test_mark_event_time_not_next_funding_time():
    obj=fetcher()
    obj._handle_ws_message(json.dumps(dict(e="markPriceUpdate",p="100",E=1000,T=999999)))
    assert obj._reference_mark["event_time"]==1000
