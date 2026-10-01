# -*- coding: utf-8 -*-
"""Real-time market context from Binance aggTrade and depth streams."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from threading import Lock
from typing import Any, Optional

import numpy as np
import pandas as pd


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

    @staticmethod
    def _finite(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    def is_stale(self, max_age_seconds: float) -> bool:
        if self.updated_at is None or not self._finite(max_age_seconds) or float(max_age_seconds) <= 0:
            return True
        try:
            updated = self.updated_at
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - updated).total_seconds()
        except (AttributeError, TypeError, ValueError):
            return True
        return not math.isfinite(age) or age > float(max_age_seconds)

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
    if (
        not MarketContextSnapshot._finite(max_age_seconds)
        or float(max_age_seconds) <= 0
        or not MarketContextSnapshot._finite(max_spread_bps)
        or float(max_spread_bps) < 0
        or not MarketContextSnapshot._finite(min_abs_imbalance)
        or float(min_abs_imbalance) < 0
    ):
        return False, "context_limits_invalid"
    if snapshot.is_stale(max_age_seconds):
        return False, "context_stale"
    if snapshot.spread_bps is None:
        return False, "spread_missing"
    if not snapshot._finite(snapshot.spread_bps) or float(snapshot.spread_bps) < 0:
        return False, "spread_invalid"
    if snapshot.spread_bps > max_spread_bps:
        return False, "spread_wide"
    if snapshot.order_book_imbalance is None:
        return False, "imbalance_missing"
    if not snapshot._finite(snapshot.order_book_imbalance):
        return False, "imbalance_invalid"

    signed_imbalance = snapshot.order_book_imbalance if direction == "LONG" else -snapshot.order_book_imbalance
    if signed_imbalance < min_abs_imbalance:
        return False, "orderbook_weak"

    if require_delta_agreement:
        if not snapshot._finite(snapshot.delta_1m):
            return False, "delta_invalid"
        signed_delta = snapshot.delta_1m if direction == "LONG" else -snapshot.delta_1m
        if signed_delta <= 0:
            return False, "delta_disagreement"

    if require_vwap_agreement:
        if snapshot.last_price is None or snapshot.realtime_vwap is None:
            return False, "vwap_missing"
        if (
            not snapshot._finite(snapshot.last_price)
            or not snapshot._finite(snapshot.realtime_vwap)
            or float(snapshot.last_price) <= 0
            or float(snapshot.realtime_vwap) <= 0
        ):
            return False, "vwap_invalid"
        if direction == "LONG" and snapshot.last_price < snapshot.realtime_vwap:
            return False, "vwap_wrong_side"
        if direction == "SHORT" and snapshot.last_price > snapshot.realtime_vwap:
            return False, "vwap_wrong_side"

    return True, "ok"


class ClosedBarFlowAggregator:
    """Aggregate aggTrades into causal, completed-bar microstructure rows.

    This is deliberately distinct from :class:`MarketContextEngine`: the
    latter is a low-latency execution snapshot, whereas this class produces
    the exact 1h fields used by research spot/perp features.  A bar is never
    exposed until its entire interval is closed.
    """

    OUTPUT_COLUMNS = (
        "agg_trade_count",
        "agg_trade_quote_volume",
        "agg_delta_quote_volume",
        "agg_delta_ratio",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_max_trade_quote",
    )

    def __init__(self, timeframe: str = "1h", max_bars: int = 2_000):
        self.timeframe = str(timeframe).lower().strip()
        self._delta = pd.Timedelta(self.timeframe)
        if self._delta <= pd.Timedelta(0):
            raise ValueError("timeframe must be positive")
        self.max_bars = max(2, int(max_bars))
        self._lock = Lock()
        self._bars: dict[pd.Timestamp, dict[str, float]] = {}
        self._last_event_at: Optional[pd.Timestamp] = None
        self._last_agg_id: int | None = None
        self._sequence_invalid = False
        self._duplicate_count = 0

    @staticmethod
    def _event_timestamp(payload: dict[str, Any]) -> Optional[pd.Timestamp]:
        raw = payload.get("T") or payload.get("E")
        if raw is None:
            return None
        try:
            return pd.Timestamp(int(raw), unit="ms", tz="UTC").tz_localize(None)
        except (TypeError, ValueError, OverflowError):
            return None

    def _bucket_start(self, event_at: pd.Timestamp) -> pd.Timestamp:
        return event_at.floor(self._delta)

    def _trim_locked(self) -> None:
        excess = len(self._bars) - self.max_bars
        if excess <= 0:
            return
        for timestamp in sorted(self._bars)[:excess]:
            del self._bars[timestamp]

    def handle_agg_trade(self, payload: dict[str, Any]) -> None:
        """Add one Binance aggTrade, preserving its aggressive-side meaning."""
        event_at = self._event_timestamp(payload)
        if event_at is None:
            return
        try:
            price = float(payload["p"])
            quantity = float(payload["q"])
        except (KeyError, TypeError, ValueError):
            return
        if not np.isfinite(price) or not np.isfinite(quantity) or price <= 0 or quantity <= 0:
            return

        quote = price * quantity
        buyer_is_maker = bool(payload.get("m", False))
        signed_quote = -quote if buyer_is_maker else quote
        bucket = self._bucket_start(event_at)

        with self._lock:
            # A reconnect may deliver the last event again. It must not
            # double volume/delta. Gaps/out-of-order events are diagnostic
            # blockers, never evidence of a complete reference feed.
            raw_id = payload.get("a")
            if type(raw_id) is int and raw_id >= 0:
                if self._last_agg_id is not None and raw_id <= self._last_agg_id:
                    self._duplicate_count += 1
                    if raw_id < self._last_agg_id:
                        self._sequence_invalid = True
                    return
                if self._last_agg_id is not None and raw_id != self._last_agg_id + 1:
                    self._sequence_invalid = True
                self._last_agg_id = raw_id
            else:
                self._sequence_invalid = True
            row = self._bars.setdefault(
                bucket,
                {
                    "agg_trade_count": 0.0,
                    "agg_trade_quote_volume": 0.0,
                    "agg_delta_quote_volume": 0.0,
                    "agg_large_buy_quote_10k": 0.0,
                    "agg_large_sell_quote_10k": 0.0,
                    "agg_large_buy_quote_50k": 0.0,
                    "agg_large_sell_quote_50k": 0.0,
                    "agg_max_trade_quote": 0.0,
                },
            )
            row["agg_trade_count"] += 1.0
            row["agg_trade_quote_volume"] += quote
            row["agg_delta_quote_volume"] += signed_quote
            row["agg_max_trade_quote"] = max(row["agg_max_trade_quote"], quote)
            side = "sell" if buyer_is_maker else "buy"
            if quote >= 10_000.0:
                row[f"agg_large_{side}_quote_10k"] += quote
            if quote >= 50_000.0:
                row[f"agg_large_{side}_quote_50k"] += quote
            self._last_event_at = event_at
            self._trim_locked()

    def reference_source_status(self) -> dict[str, Any]:
        """Sequence evidence alone does not prove bootstrap/bar coverage."""
        with self._lock:
            return {
                "last_aggregate_id": self._last_agg_id,
                "sequence_invalid": self._sequence_invalid,
                "duplicate_count": self._duplicate_count,
                "coverage_verified": False,
                "reference_ready": False,
                "reason": "COMPLETE_BAR_COVERAGE_NOT_ATTESTED",
            }

    @staticmethod
    def _normalize_as_of(as_of: Optional[pd.Timestamp | datetime]) -> pd.Timestamp:
        value = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return value

    def completed_frame(self, *, as_of: Optional[pd.Timestamp | datetime] = None) -> pd.DataFrame:
        """Return only fully closed intervals as an exact-timestamp frame."""
        cutoff = self._normalize_as_of(as_of)
        with self._lock:
            rows = [
                (timestamp, values.copy())
                for timestamp, values in self._bars.items()
                if timestamp + self._delta <= cutoff
            ]
        if not rows:
            return pd.DataFrame(columns=self.OUTPUT_COLUMNS, index=pd.DatetimeIndex([], name="timestamp"))

        index, values = zip(*sorted(rows, key=lambda item: item[0]))
        out = pd.DataFrame(list(values), index=pd.DatetimeIndex(index, name="timestamp"))
        out["agg_delta_ratio"] = (
            out["agg_delta_quote_volume"]
            / out["agg_trade_quote_volume"].replace(0.0, np.nan)
        ).replace([np.inf, -np.inf], np.nan)
        return out.reindex(columns=self.OUTPUT_COLUMNS)

    def seed_completed_frame(self, frame: pd.DataFrame) -> None:
        """Restore previously persisted closed bars without inventing events."""

        if frame is None or frame.empty:
            return
        restored = frame.copy()
        restored.index = pd.to_datetime(restored.index, errors="coerce")
        restored = restored[~restored.index.isna()].sort_index().tail(self.max_bars)
        with self._lock:
            for timestamp, values in restored.iterrows():
                row: dict[str, float] = {}
                for column in self.OUTPUT_COLUMNS:
                    if column == "agg_delta_ratio":
                        continue
                    value = pd.to_numeric(values.get(column), errors="coerce")
                    row[column] = float(value) if pd.notna(value) else 0.0
                self._bars[pd.Timestamp(timestamp)] = row
            if len(restored):
                self._last_event_at = pd.Timestamp(restored.index.max()) + self._delta
            self._trim_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            bucket_count = len(self._bars)
            latest_bucket = max(self._bars) if self._bars else None
            latest_event = self._last_event_at
        return {
            "timeframe": self.timeframe,
            "buffered_bars": int(bucket_count),
            "latest_bucket": latest_bucket.isoformat() if latest_bucket is not None else None,
            "last_event_at": latest_event.isoformat() if latest_event is not None else None,
        }


class ClosedBarDepthAggregator:
    """Compress partial-depth updates into causal closed-bar diagnostics."""

    OUTPUT_COLUMNS = (
        "depth_snapshot_count",
        "depth_max_gap_seconds",
        "depth_bid_volume_first",
        "depth_bid_volume_min",
        "depth_bid_volume_mean",
        "depth_bid_volume_last",
        "depth_ask_volume_first",
        "depth_ask_volume_min",
        "depth_ask_volume_mean",
        "depth_ask_volume_last",
        "depth_imbalance_mean",
        "depth_imbalance_last",
        "depth_spread_bps_mean",
        "depth_spread_bps_max",
        "depth_spread_bps_last",
    )

    def __init__(self, timeframe: str = "1h", max_bars: int = 2_000):
        self.timeframe = str(timeframe).lower().strip()
        self._delta = pd.Timedelta(self.timeframe)
        if self._delta <= pd.Timedelta(0):
            raise ValueError("timeframe must be positive")
        self.max_bars = max(2, int(max_bars))
        self._lock = Lock()
        self._bars: dict[pd.Timestamp, dict[str, float]] = {}
        self._last_event_at: Optional[pd.Timestamp] = None

    def _trim_locked(self) -> None:
        excess = len(self._bars) - self.max_bars
        for timestamp in sorted(self._bars)[: max(0, excess)]:
            del self._bars[timestamp]

    def handle_depth(self, payload: dict[str, Any]) -> None:
        event_at = ClosedBarFlowAggregator._event_timestamp(payload)
        bids = payload.get("bids") or payload.get("b") or []
        asks = payload.get("asks") or payload.get("a") or []
        if event_at is None or not bids or not asks:
            return
        try:
            bid_prices = [float(level[0]) for level in bids]
            ask_prices = [float(level[0]) for level in asks]
            bid_volume = sum(float(level[1]) for level in bids)
            ask_volume = sum(float(level[1]) for level in asks)
            best_bid = max(bid_prices)
            best_ask = min(ask_prices)
        except (TypeError, ValueError, IndexError):
            return
        total = bid_volume + ask_volume
        mid = (best_bid + best_ask) / 2.0
        if total <= 0 or mid <= 0 or best_ask < best_bid:
            return
        imbalance = (bid_volume - ask_volume) / total
        spread_bps = ((best_ask - best_bid) / mid) * 10_000.0
        values = (bid_volume, ask_volume, imbalance, spread_bps)
        if not all(np.isfinite(value) for value in values):
            return

        bucket = event_at.floor(self._delta)
        with self._lock:
            row = self._bars.get(bucket)
            event_seconds = float(event_at.timestamp())
            if row is None:
                row = {
                    "depth_snapshot_count": 0.0,
                    "depth_max_gap_seconds": 0.0,
                    "depth_bid_volume_first": bid_volume,
                    "depth_bid_volume_min": bid_volume,
                    "_depth_bid_volume_sum": 0.0,
                    "depth_bid_volume_last": bid_volume,
                    "depth_ask_volume_first": ask_volume,
                    "depth_ask_volume_min": ask_volume,
                    "_depth_ask_volume_sum": 0.0,
                    "depth_ask_volume_last": ask_volume,
                    "_depth_imbalance_sum": 0.0,
                    "depth_imbalance_last": imbalance,
                    "_depth_spread_bps_sum": 0.0,
                    "depth_spread_bps_max": spread_bps,
                    "depth_spread_bps_last": spread_bps,
                    "_last_event_seconds": event_seconds,
                }
                self._bars[bucket] = row
            else:
                gap = max(0.0, event_seconds - row["_last_event_seconds"])
                row["depth_max_gap_seconds"] = max(row["depth_max_gap_seconds"], gap)
            row["depth_snapshot_count"] += 1.0
            row["depth_bid_volume_min"] = min(row["depth_bid_volume_min"], bid_volume)
            row["_depth_bid_volume_sum"] += bid_volume
            row["depth_bid_volume_last"] = bid_volume
            row["depth_ask_volume_min"] = min(row["depth_ask_volume_min"], ask_volume)
            row["_depth_ask_volume_sum"] += ask_volume
            row["depth_ask_volume_last"] = ask_volume
            row["_depth_imbalance_sum"] += imbalance
            row["depth_imbalance_last"] = imbalance
            row["_depth_spread_bps_sum"] += spread_bps
            row["depth_spread_bps_max"] = max(row["depth_spread_bps_max"], spread_bps)
            row["depth_spread_bps_last"] = spread_bps
            row["_last_event_seconds"] = event_seconds
            self._last_event_at = event_at
            self._trim_locked()

    def completed_frame(
        self, *, as_of: Optional[pd.Timestamp | datetime] = None
    ) -> pd.DataFrame:
        cutoff = ClosedBarFlowAggregator._normalize_as_of(as_of)
        with self._lock:
            rows = [
                (timestamp, values.copy())
                for timestamp, values in self._bars.items()
                if timestamp + self._delta <= cutoff
            ]
        if not rows:
            return pd.DataFrame(
                columns=self.OUTPUT_COLUMNS,
                index=pd.DatetimeIndex([], name="timestamp"),
            )
        output: list[dict[str, float]] = []
        index: list[pd.Timestamp] = []
        for timestamp, row in sorted(rows, key=lambda item: item[0]):
            count = max(1.0, row["depth_snapshot_count"])
            values = {key: row[key] for key in self.OUTPUT_COLUMNS if key in row}
            values["depth_bid_volume_mean"] = row["_depth_bid_volume_sum"] / count
            values["depth_ask_volume_mean"] = row["_depth_ask_volume_sum"] / count
            values["depth_imbalance_mean"] = row["_depth_imbalance_sum"] / count
            values["depth_spread_bps_mean"] = row["_depth_spread_bps_sum"] / count
            output.append(values)
            index.append(timestamp)
        return pd.DataFrame(
            output, index=pd.DatetimeIndex(index, name="timestamp")
        ).reindex(columns=self.OUTPUT_COLUMNS)

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest_bucket = max(self._bars) if self._bars else None
            latest_event = self._last_event_at
            count = len(self._bars)
        return {
            "timeframe": self.timeframe,
            "buffered_bars": int(count),
            "latest_bucket": latest_bucket.isoformat() if latest_bucket is not None else None,
            "last_event_at": latest_event.isoformat() if latest_event is not None else None,
            "source_quality": "BINANCE_PARTIAL_TOP20_DEPTH_STREAM",
        }
