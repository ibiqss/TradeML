"""Data feed module."""

from data_feed.historical_feed import HistoricalFeed
from data_feed.live_feed import LiveFeed
from data_feed.websocket import (
    ExchangeWebSocket,
    WebSocketHandler,
    BinanceWebSocket,
    BybitWebSocket,
)

# Optional: Binance data fetcher
try:
    from data_feed.binance_fetcher import BinanceDataFetcher, download_binance_data
    BINANCE_FETCHER_AVAILABLE = True
except ImportError:
    BinanceDataFetcher = None
    download_binance_data = None
    BINANCE_FETCHER_AVAILABLE = False

__all__ = [
    "HistoricalFeed",
    "LiveFeed",
    "ExchangeWebSocket",
    "WebSocketHandler",
    "BinanceWebSocket",
    "BybitWebSocket",
    "BinanceDataFetcher",
    "download_binance_data",
    "BINANCE_FETCHER_AVAILABLE",
]
