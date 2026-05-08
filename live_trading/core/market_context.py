# -*- coding: utf-8 -*-
"""Real-time market context from Binance aggTrade and depth streams."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional


@dataclass(frozen=True)
class MarketContextSnapshot:
    symbol: str
    updated_at: Optional[datetime]
    last_price: Optional[float]
    realtime_vwap: Optional[float]
    price_vs_vwap_pct: Optional[float]
    cvd_session: float
    delta_1m: float
    delta_5m: float
    trade_volume_1m: float
    trade_volume_5m: float
    bid_volume: Optional[float]
    ask_volume: Optional[float]
    order_book_imbalance: Optional[float]
    spread_bps: Optional[float]

    def is_stale(self, max_age_seconds: float) -> bool:
        if self.updated_at is None:
            return True
        return (datetime.now(timezone.utc) - self.updated_at).total_seconds() > max_age_seconds

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "last_price": self.last_price,
            "realtime_vwap": self.realtime_vwap,
            "price_vs_vwap_pct": self.price_vs_vwap_pct,
            "cvd_session": self.cvd_session,
            "delta_1m": self.delta_1m,
            "delta_5m": self.delta_5m,
            "trade_volume_1m": self.trade_volume_1m,
            "trade_volume_5m": self.trade_volume_5m,
            "bid_volume": self.bid_volume,
            "ask_volume": self.ask_volume,
            "order_book_imbalance": self.order_book_imbalance,
            "spread_bps": self.spread_bps,
        }


class MarketContextEngine:
    """Maintains low-latency trend intent metrics for one symbol."""

    def __init__(self, symbol: str, max_trade_age_seconds: int = 900):
        self.symbol = symbol
        self.max_trade_age_seconds = int(max_trade_age_seconds)
        self._lock = Lock()
        self._trades: deque[tuple[float, float, float, float]] = deque()
        self._cvd_session = 0.0
        self._sum_pv = 0.0
        self._sum_qty = 0.0
        self._last_price: Optional[float] = None
        self._bid_volume: Optional[float] = None
        self._ask_volume: Optional[float] = None
        self._imbalance: Optional[float] = None
        self._spread_bps: Optional[float] = None
        self._updated_at: Optional[datetime] = None

    @staticmethod
    def _event_time_seconds(payload: dict[str, Any]) -> float:
        raw = payload.get("T") or payload.get("E")
        if raw is None:
            return datetime.now(timezone.utc).timestamp()
        return float(raw) / 1000.0

    def _prune_locked(self, now_seconds: float) -> None:
        cutoff = now_seconds - self.max_trade_age_seconds
        while self._trades and self._trades[0][0] < cutoff:
            self._trades.popleft()

    def handle_agg_trade(self, payload: dict[str, Any]) -> None:
        """Update CVD/VWAP from Binance aggTrade payload.

        Binance aggTrade field ``m`` means buyer is maker. If buyer is maker,
        the aggressive side was sell; otherwise the aggressive side was buy.
        """
        try:
            price = float(payload["p"])
            qty = float(payload["q"])
            buyer_is_maker = bool(payload.get("m", False))
            ts_seconds = self._event_time_seconds(payload)
        except Exception:
            return

        if price <= 0 or qty <= 0:
            return

        signed_qty = -qty if buyer_is_maker else qty
        updated_at = datetime.fromtimestamp(ts_seconds, tz=timezone.utc)

        with self._lock:
            self._last_price = price
            self._cvd_session += signed_qty
            self._sum_pv += price * qty
            self._sum_qty += qty
            self._trades.append((ts_seconds, signed_qty, qty, price))
            self._prune_locked(ts_seconds)
            self._updated_at = updated_at

    def handle_depth(self, payload: dict[str, Any]) -> None:
        """Update top-of-book imbalance and spread from depth5/depth10 payload."""
        bids = payload.get("bids") or payload.get("b") or []
        asks = payload.get("asks") or payload.get("a") or []
        if not bids or not asks:
            return

        try:
            bid_prices = [float(level[0]) for level in bids]
            ask_prices = [float(level[0]) for level in asks]
            bid_volume = sum(float(level[1]) for level in bids)
            ask_volume = sum(float(level[1]) for level in asks)
            best_bid = max(bid_prices)
            best_ask = min(ask_prices)
        except Exception:
            return

        total = bid_volume + ask_volume
        if total <= 0 or best_bid <= 0 or best_ask <= 0:
            return

        mid = (best_bid + best_ask) / 2.0
        imbalance = (bid_volume - ask_volume) / total
        spread_bps = ((best_ask - best_bid) / mid) * 10000.0 if mid > 0 else None
        event_ms = payload.get("E") or payload.get("T")
        updated_at = (
            datetime.fromtimestamp(float(event_ms) / 1000.0, tz=timezone.utc)
            if event_ms is not None
            else datetime.now(timezone.utc)
        )

        with self._lock:
            self._bid_volume = bid_volume
            self._ask_volume = ask_volume
            self._imbalance = imbalance
            self._spread_bps = spread_bps
            self._updated_at = updated_at

    def snapshot(self) -> MarketContextSnapshot:
        now_seconds = datetime.now(timezone.utc).timestamp()
        with self._lock:
            self._prune_locked(now_seconds)
            delta_1m = sum(t[1] for t in self._trades if t[0] >= now_seconds - 60)
            delta_5m = sum(t[1] for t in self._trades if t[0] >= now_seconds - 300)
            vol_1m = sum(t[2] for t in self._trades if t[0] >= now_seconds - 60)
            vol_5m = sum(t[2] for t in self._trades if t[0] >= now_seconds - 300)
            vwap = self._sum_pv / self._sum_qty if self._sum_qty > 0 else None
            price_vs_vwap = (
                ((self._last_price - vwap) / vwap) * 100.0
                if self._last_price is not None and vwap and vwap > 0
                else None
            )
            return MarketContextSnapshot(
                symbol=self.symbol,
                updated_at=self._updated_at,
                last_price=self._last_price,
                realtime_vwap=vwap,
                price_vs_vwap_pct=price_vs_vwap,
                cvd_session=self._cvd_session,
                delta_1m=delta_1m,
                delta_5m=delta_5m,
                trade_volume_1m=vol_1m,
                trade_volume_5m=vol_5m,
                bid_volume=self._bid_volume,
                ask_volume=self._ask_volume,
                order_book_imbalance=self._imbalance,
                spread_bps=self._spread_bps,
            )


def context_gate_allows(
    snapshot: MarketContextSnapshot,
    side: str,
    *,
    max_age_seconds: float,
    max_spread_bps: float,
    min_abs_imbalance: float,
    require_delta_agreement: bool = True,
    require_vwap_agreement: bool = True,
) -> tuple[bool, str]:
    """Return whether market context agrees with a LONG/SHORT entry."""
    direction = str(side).upper()
    if direction not in {"LONG", "SHORT"}:
        return False, "invalid_side"
    if snapshot.is_stale(max_age_seconds):
        return False, "context_stale"
    if snapshot.spread_bps is None:
        return False, "spread_missing"
    if snapshot.spread_bps > max_spread_bps:
        return False, "spread_wide"
    if snapshot.order_book_imbalance is None:
        return False, "imbalance_missing"

    signed_imbalance = snapshot.order_book_imbalance if direction == "LONG" else -snapshot.order_book_imbalance
    if signed_imbalance < min_abs_imbalance:
        return False, "orderbook_weak"

    if require_delta_agreement:
        signed_delta = snapshot.delta_1m if direction == "LONG" else -snapshot.delta_1m
        if signed_delta <= 0:
            return False, "delta_disagreement"

    if require_vwap_agreement:
        if snapshot.last_price is None or snapshot.realtime_vwap is None:
            return False, "vwap_missing"
        if direction == "LONG" and snapshot.last_price < snapshot.realtime_vwap:
            return False, "vwap_wrong_side"
        if direction == "SHORT" and snapshot.last_price > snapshot.realtime_vwap:
            return False, "vwap_wrong_side"

    return True, "ok"
