# -*- coding: utf-8 -*-
"""
live_trading.core — modular trading bot components.

Public API:
    LiveTradingBot  — main orchestrator
    BotConfig       — configuration dataclass
    SignalEngine    — strategy-routed signal generation
    RiskEngine      — position sizing & risk management
    OrderExecutor   — market / SL / TP orders
    EntryEngine     — entry execution & pre-entry checks
    ExitEngine      — exit conditions, PnL, trade recording
    StrategyRulesLoader — readonly ML rules loader (replaces AutoStrategyBuilder)
    PositionManager — open position tracker
    DataFetcher     — OHLCV candle data
    TelegramNotifier— Telegram messages
    MetricsExporter — JSON metrics for dashboard
    TradeResult     — immutable trade record
    TradeHistoryManager — persistent JSON trade log
    Signal, TradeSetup, Position — shared data models
"""

from .config import BotConfig
from .models import Signal, TradeSetup, Position
from .signal_engine import SignalEngine
from .risk_engine import RiskEngine
from .order_executor import OrderExecutor
from .position import PositionManager, TradeResult, TradeHistoryManager
from .data_fetcher import DataFetcher
from .telegram import TelegramNotifier
from .metrics import MetricsExporter
from .entry_engine import EntryEngine
from .exit_engine import ExitEngine
from .bot import LiveTradingBot
from .strategy_builder import StrategyRulesLoader, AutoStrategyBuilder

__all__ = [
    "LiveTradingBot",
    "BotConfig",
    "SignalEngine",
    "RiskEngine",
    "OrderExecutor",
    "EntryEngine",
    "ExitEngine",
    "StrategyRulesLoader",
    "AutoStrategyBuilder",  # backward compat alias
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
