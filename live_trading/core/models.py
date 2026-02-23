# -*- coding: utf-8 -*-
"""
Shared data models: Signal, TradeSetup, Position (immutable).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from dataclasses import dataclass, field, replace
from enum import Enum


class Signal(Enum):
    LONG = "long"
    SHORT = "short"
    NONE = "none"


@dataclass(frozen=True)
class TradeSetup:
    signal: Signal
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    reason: str = ""
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Position:
    """Immutable position record. Use dataclasses.replace() to create updated copies."""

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
    # Combo overrides (forwarded from GA strategy)
    combo_trail_activation: Optional[float] = None  # ATR mult for trail start
    combo_trail_step: Optional[float] = None  # ATR mult for trail distance
    combo_max_bars: Optional[int] = None  # Max bars before force exit
    combo_cooldown: Optional[int] = None  # Cooldown bars after trade
