# -*- coding: utf-8 -*-
"""
Position manager and trade history (persistent JSON-based trade log).
"""

from __future__ import annotations

import json
from typing import Optional, List
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict

from .config import logger
from .models import Position

from dataclasses import replace as _replace


class PositionManager:
    """Track and manage open position (immutable Position objects)."""

    def __init__(self):
        self.position: Optional[Position] = None
        self.last_trade_candle_time: Optional[datetime] = None

    def has_position(self) -> bool:
        return self.position is not None

    def open_position(
        self,
        side: str,
        entry: float,
        size: float,
        sl: float,
        tp: float,
        candle_time: datetime,
        entry_volume: float = 0.0,
        execution_contract: Optional[str] = None,
        frozen_has_take_profit: bool = False,
    ):
        """Record new position."""
        self.position = Position(
            side=side,
            entry_price=entry,
            size=size,
            stop_loss=sl,
            take_profit=tp,
            entry_time=datetime.now(timezone.utc),
            entry_volume=entry_volume,
            highest_price=entry,  # Initialize to entry (defensive)
            execution_contract=execution_contract,
            frozen_has_take_profit=bool(frozen_has_take_profit),
        )
        if candle_time.tzinfo is None:
            candle_time = candle_time.replace(tzinfo=timezone.utc)
        else:
            candle_time = candle_time.astimezone(timezone.utc)
        self.last_trade_candle_time = candle_time

    def set_order_ids(self, sl_id: Optional[str], tp_id: Optional[str]):
        """Store SL/TP order IDs (creates new immutable Position)."""
        if self.position:
            self.position = _replace(
                self.position, sl_order_id=sl_id, tp_order_id=tp_id
            )

    def update_position(self, new_pos: Position):
        """Replace current position with an updated copy."""
        self.position = new_pos

    def close_position(self) -> Optional[Position]:
        """Clear position and return it."""
        pos = self.position
        self.position = None
        return pos


@dataclass(frozen=True)
class TradeResult:
    """Immutable record of a completed trade."""

    trade_id: int
    side: str
    entry_price: float
    exit_price: float
    size: float
    pnl_usdt: float
    pnl_pct: float
    exit_type: (
        str  # SL, TP, STALE, MAX_TIME, RETRACE, TRAILING, PARTIAL, REVERSAL, EXCHANGE
    )
    duration_bars: int
    duration_minutes: float
    entry_time: str
    exit_time: str
    rr_ratio: float
    leverage: int
    balance_after: float


class TradeHistoryManager:
    """Append-only JSON trade history with cumulative stats."""

    def __init__(self, history_path: Path):
        self._path = history_path
        self._trades: List[dict] = self._load()

    @property
    def trades(self) -> List[dict]:
        """Public read-only access to trade list."""
        return self._trades

    def _load(self) -> List[dict]:
        """Load existing trade history."""
        if self._path.exists():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return data.get("trades", [])
            except (json.JSONDecodeError, KeyError):
                return []
        return []

    def _save(self) -> None:
        """Save trade history with stats."""
        stats = self.get_stats()
        data = {
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "stats": stats,
            "trades": self._trades,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def record_trade(self, result: TradeResult) -> None:
        """Append a completed trade and save."""
        self._trades.append(asdict(result))
        self._save()
        logger.info(f"Trade #{result.trade_id} saved to history")

    def get_stats(self) -> dict:
        """Calculate cumulative stats from trade history."""
        if not self._trades:
            return {
                "total": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
                "avg_pnl": 0.0,
                "best": 0.0,
                "worst": 0.0,
            }

        pnls = [t["pnl_usdt"] for t in self._trades]
        wins = sum(1 for p in pnls if p > 0)
        losses = sum(1 for p in pnls if p <= 0)

        return {
            "total": len(self._trades),
            "wins": wins,
            "losses": losses,
            "win_rate": wins / len(self._trades) * 100 if self._trades else 0.0,
            "total_pnl": sum(pnls),
            "avg_pnl": sum(pnls) / len(pnls),
            "best": max(pnls),
            "worst": min(pnls),
        }

    def get_today_stats(self) -> dict:
        """Get today's stats only."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today_trades = [t for t in self._trades if t["exit_time"].startswith(today)]
        if not today_trades:
            return {
                "total": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
            }

        pnls = [t["pnl_usdt"] for t in today_trades]
        wins = sum(1 for p in pnls if p > 0)

        return {
            "total": len(today_trades),
            "wins": wins,
            "losses": len(today_trades) - wins,
            "win_rate": wins / len(today_trades) * 100,
            "total_pnl": sum(pnls),
        }

    @property
    def next_trade_id(self) -> int:
        """Get next trade ID."""
        if not self._trades:
            return 1
        return max(t.get("trade_id", 0) for t in self._trades) + 1
