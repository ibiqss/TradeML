# -*- coding: utf-8 -*-
"""
Shared data models: Signal, TradeSetup, Position.
"""
from datetime import datetime
from typing import Optional
from dataclasses import dataclass
from enum import Enum


class Signal(Enum):
    LONG = "long"
    SHORT = "short"
    NONE = "none"


@dataclass
class TradeSetup:
    signal: Signal
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    reason: str = ""


@dataclass
class Position:
    side: str
    entry_price: float
    size: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    sl_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    breakeven_done: bool = False
    partial_close_done: bool = False
    entry_volume: float = 0.0
    entry_atr: float = 0.0  # ATR at entry time (used for trailing stop)
    # Bar tracking fields
    bars_in_trade: int = 0
    highest_pnl: float = 0.0
    highest_price: float = 0.0
    last_bar_time: Optional[datetime] = None
