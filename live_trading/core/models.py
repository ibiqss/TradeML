# -*- coding: utf-8 -*-
"""
Shared data models: Signal, TradeSetup, Position (immutable).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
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
    metadata: Dict[str, Any] = field(default_factory=dict)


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
    # Combo exit params — were missing (live was using outdated config defaults)
    combo_partial_close_pct: Optional[float] = None  # percent threshold (e.g. 5.0)
    combo_partial_size: Optional[float] = None  # fraction to close (0.3 = 30%)
    combo_stale_min_profit: Optional[float] = (
        None  # min profit to avoid stale exit (decimal)
    )
    combo_stale_timeout_bars: Optional[int] = None  # bars before stale check
    combo_retrace_trigger: Optional[float] = None  # percent threshold (e.g. 5.0)
    combo_retrace_exit_pct: Optional[float] = None  # retrace percent from peak
    # Entry filter overrides (backtest-live parity)
    combo_filter_wick_rejection: Optional[bool] = None
    combo_filter_wick_min_pct: Optional[float] = None
    combo_filter_atr_regime: Optional[bool] = None
    combo_filter_atr_min_ratio: Optional[float] = None
    combo_filter_atr_max_ratio: Optional[float] = None
    combo_filter_volume_confirm: Optional[bool] = None
    combo_filter_volume_min_ratio: Optional[float] = None
    combo_filter_body_quality: Optional[bool] = None
    combo_filter_body_min_ratio: Optional[float] = None
    combo_filter_body_max_ratio: Optional[float] = None
    combo_filter_rsi_guard: Optional[bool] = None
    combo_filter_rsi_ob: Optional[float] = None
    combo_filter_rsi_os: Optional[float] = None
    # Exit overrides
    combo_exit_vol_dryup: Optional[bool] = None
    combo_exit_vol_dryup_ratio: Optional[float] = None
    combo_exit_vol_dryup_lookback: Optional[int] = None
    combo_exit_mom_fade: Optional[bool] = None
    combo_exit_mom_fade_threshold: Optional[float] = None
    combo_exit_mom_fade_min_bars: Optional[int] = None
    # Immutable execution contract for a specifically validated research candidate.
    # Empty for legacy/standard strategies.
    execution_contract: Optional[str] = None
    frozen_has_take_profit: bool = False
