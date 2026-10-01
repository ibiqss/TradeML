# -*- coding: utf-8 -*-
"""
SymbolContext — per-symbol trading context for multi-pair bot.

Each SymbolContext holds independent data pipeline, signal engine,
entry/exit engines, and position manager for one trading pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Callable

import ccxt

from .config import BotConfig, logger
from .data_fetcher import DataFetcher
from .signal_engine import SignalEngine
from .entry_engine import EntryEngine
from .exit_engine import ExitEngine
from .position import PositionManager, TradeHistoryManager
from .order_executor import OrderExecutor
from .risk_engine import RiskEngine
from .symbols import normalize_binance_symbol


@dataclass
class SymbolContext:
    """Per-symbol trading context with independent data pipeline.

    Each symbol gets its own:
    - DataFetcher (+ WebSocket stream)
    - SignalEngine (strategy analysis)
    - EntryEngine / ExitEngine (order execution)
    - PositionManager (position tracking)

    Shared across symbols:
    - RiskEngine (portfolio-level risk)
    - Exchange connection
    """

    symbol: str
    data_fetcher: DataFetcher
    signal_engine: SignalEngine
    entry_engine: EntryEngine
    exit_engine: ExitEngine
    position_manager: PositionManager
    last_candle_time: Optional[datetime] = None
    last_rest_refresh: Optional[datetime] = None
    signal_pending: bool = False
    consecutive_errors: int = 0
    paper_recovery_done: bool = False


def create_symbol_config(base_config: BotConfig, symbol: str) -> BotConfig:
    """Create a symbol-specific config copy (immutable pattern).

    Copies the base config and overrides the symbol field.
    This ensures each DataFetcher/SignalEngine uses the correct symbol.
    """
    from dataclasses import fields as dc_fields

    kwargs = {f.name: getattr(base_config, f.name) for f in dc_fields(base_config)}
    kwargs["symbol"] = symbol
    leverage_map = getattr(base_config, "research_symbol_leverage", None) or {}
    symbol_key = normalize_binance_symbol(symbol)
    if symbol_key in leverage_map:
        kwargs["leverage"] = int(leverage_map[symbol_key])
    return BotConfig(**kwargs)


def create_symbol_context(
    exchange: ccxt.Exchange,
    base_config: BotConfig,
    symbol: str,
    risk_engine: RiskEngine,
    trade_history: TradeHistoryManager,
    notify_fn: Callable,
    sync_balance_fn: Callable,
    event_callback: Optional[Callable] = None,
) -> SymbolContext:
    """Factory: create a complete SymbolContext for one trading pair.

    Args:
        exchange: Shared exchange connection.
        base_config: Base bot configuration.
        symbol: Trading pair symbol (e.g., "SOL/USDT").
        risk_engine: Shared portfolio-level risk engine.
        trade_history: Shared trade history manager.
        notify_fn: Telegram notification function.
        sync_balance_fn: Balance sync callback.

    Returns:
        Fully initialized SymbolContext.
    """
    sym_config = create_symbol_config(base_config, symbol)

    data_fetcher = DataFetcher(exchange, sym_config)
    signal_engine = SignalEngine(sym_config)
    order_executor = OrderExecutor(
        exchange,
        sym_config,
        audit_callback=event_callback,
    )
    position_manager = PositionManager()

    entry_engine = EntryEngine(
        config=sym_config,
        exchange=exchange,
        order_executor=order_executor,
        risk_engine=risk_engine,
        position_manager=position_manager,
        data_fetcher=data_fetcher,
        trade_history=trade_history,
        notify_fn=notify_fn,
        event_callback=event_callback,
    )

    exit_engine = ExitEngine(
        config=sym_config,
        exchange=exchange,
        order_executor=order_executor,
        risk_engine=risk_engine,
        position_manager=position_manager,
        data_fetcher=data_fetcher,
        signal_engine=signal_engine,
        trade_history=trade_history,
        notify_fn=notify_fn,
        sync_balance_fn=sync_balance_fn,
        event_callback=event_callback,
    )

    logger.info(f"Created SymbolContext for {symbol}")
    return SymbolContext(
        symbol=symbol,
        data_fetcher=data_fetcher,
        signal_engine=signal_engine,
        entry_engine=entry_engine,
        exit_engine=exit_engine,
        position_manager=position_manager,
    )
