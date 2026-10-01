# -*- coding: utf-8 -*-
"""live_trading.core — modular trading bot components."""

from __future__ import annotations

from importlib import import_module

# Research contract/bundle imports must not import exchange clients, metrics
# servers or Telegram. Runtime components are resolved only when requested.
_MODULES = {
    "BotConfig": "config", "Signal": "models", "TradeSetup": "models", "Position": "models",
    "SignalEngine": "signal_engine", "RiskEngine": "risk_engine", "OrderExecutor": "order_executor",
    "PositionManager": "position", "TradeResult": "position", "TradeHistoryManager": "position",
    "DataFetcher": "data_fetcher", "TelegramNotifier": "telegram", "MetricsExporter": "metrics",
    "EntryEngine": "entry_engine", "ExitEngine": "exit_engine", "LiveTradingBot": "bot",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "LiveTradingBot",
    "BotConfig",
    "SignalEngine",
    "RiskEngine",
    "OrderExecutor",
    "EntryEngine",
    "ExitEngine",
    "PositionManager",
    "TradeResult",
    "TradeHistoryManager",
    "DataFetcher",
    "TelegramNotifier",
    "MetricsExporter",
    "Signal",
    "TradeSetup",
    "Position",
]
