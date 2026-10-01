# -*- coding: utf-8 -*-
"""
Optimized Backtest Engine
=========================
Signal-agnostic execution engine.  Signals come from an external
signal dict (``_external_signals``) keyed by timestamp.

Features:
- Exit management: SL/TP, trailing stop, partial close
- Stale timeout, early exit, retrace exit, max bars
- Walk-forward validation
- Sharpe Ratio, Profit Factor, Max Drawdown metrics
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import logging

# Ensure project root is on sys.path for strategy imports
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from strategy.indicators import calc_atr  # noqa: E402
from data.candle_clock import validate_candle_clock  # noqa: E402
from data.historical_loader import load_historical_ohlcv, resolve_historical_path  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def precompute_indicators(df_1h):
    """Pre-compute ATR (fixed period=14) for fast parquet loading."""
    df = df_1h.copy()
    c15 = df["close"]
    h15 = df["high"]
    l15 = df["low"]
    df["atr"] = calc_atr(h15, l15, c15)
    return df


# =============================================================================
# OPTIMIZED BACKTEST ENGINE (Standalone)
# =============================================================================
class OptimizedBacktest:
    def __init__(
        self,
        initial_capital=100.0,
        fixed_size_mode=False,
        # --- SL/TP ---
        sl_atr_mult=3.5,
        tp_atr_mult=3.0,
        risk_per_trade=0.08,
        fee_rate=0.001,
        maker_fee_rate=None,
        taker_fee_rate=None,
        slippage=0.0005,
        leverage=10,
        # --- Position management ---
        partial_close_pct=2.2,
        max_bars=21,
        stale_timeout_bars=0,
        stale_min_profit=0.005,
        max_risk_cap=0.20,
        loss_streak_trades=5,
        loss_streak_pnl_pct=-22,
        retrace_trigger=3.0,
        retrace_exit_pct=5.0,
        partial_size=0.5,
        trail_start=2.0,
        trail_mult_low=1.6,
        trail_mult_mid=1.4,
        trail_mult_high=1.2,
        max_loss_pct=0.25,
        # --- Execution model ---
        dual_hit_policy="conservative",
        slippage_model="dynamic",
        slippage_atr_factor=0.12,
        min_slippage=0.0001,
        max_slippage=0.003,
        spread_bps=1.5,
        entry_latency_bars=0,
        funding_rate_per_8h=0.0,
        min_notional=5.0,
        size_step=0.001,
        reject_on_min_notional=False,
        tp_fill_mode="touch",
        tp_fill_buffer_bps=0.0,
        tp_execution_mode="market",
        # --- Entry quality filters ---
        filter_volume_confirm=False,
        filter_volume_min_ratio=0.8,
        filter_wick_rejection=False,
        filter_wick_min_pct=0.15,
        filter_body_quality=False,
        filter_body_min_ratio=0.15,
        filter_body_max_ratio=0.85,
        filter_atr_regime=False,
        filter_atr_min_ratio=0.5,
        filter_atr_max_ratio=2.5,
        filter_rsi_guard=False,
        filter_rsi_ob=75.0,
        filter_rsi_os=25.0,
        # --- Exit enhancements ---
        exit_vol_dryup=False,
        exit_vol_dryup_ratio=0.4,
        exit_vol_dryup_lookback=5,
        exit_mom_fade=False,
        exit_mom_fade_threshold=0.002,
        exit_mom_fade_min_bars=10,
        **kwargs,  # Backward compat: ignore unknown params
    ):
        # Core
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.fixed_size_mode = fixed_size_mode
        self.position = None
        self.trades = []
        self.equity_curve = []
        self.entry_rejections = []

        # Loss streak pause (live parity: 3 losses → 2h pause ≈ 8 bars on 1h)
        self._consecutive_losses: int = 0
        self._pause_until_bar: int = 0  # bar index until which entries are blocked

        # Indicator params removed — signals come from ML rules

        # SL/TP & fees
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.risk_per_trade = risk_per_trade
        self.fee_rate = fee_rate
        # Binance Futures VIP0: maker=0.02%, taker=0.05%
        self.maker_fee_rate = (
            float(maker_fee_rate) if maker_fee_rate is not None else 0.0002
        )
        self.taker_fee_rate = (
            float(taker_fee_rate) if taker_fee_rate is not None else float(fee_rate)
        )
        self.slippage = slippage
        self.leverage = leverage

        # Position management
        self.partial_close_pct = partial_close_pct
        self.max_bars = max(1, int(max_bars))
        if self.max_bars > 96:
            self.max_bars = 96
        self.stale_timeout_bars = stale_timeout_bars
        self.stale_min_profit = stale_min_profit
        self.max_risk_cap = max_risk_cap
        self.loss_streak_trades = loss_streak_trades
        self.loss_streak_pnl_pct = loss_streak_pnl_pct
        self.retrace_trigger = retrace_trigger
        self.retrace_exit_pct = retrace_exit_pct
        self.partial_size = partial_size
        self.trail_start = trail_start
        self.trail_mult_low = trail_mult_low
        self.trail_mult_mid = trail_mult_mid
        self.trail_mult_high = trail_mult_high
        self.max_loss_pct = max_loss_pct

        # Execution model
        self.dual_hit_policy = str(dual_hit_policy).lower()
        if self.dual_hit_policy not in {
            "conservative",
            "distance_from_open",
            "optimistic",
        }:
            self.dual_hit_policy = "conservative"
        self.slippage_model = str(slippage_model).lower()
        self.slippage_atr_factor = slippage_atr_factor
        self.min_slippage = min_slippage
        self.max_slippage = max_slippage
        self.spread_bps = spread_bps
        self.entry_latency_bars = max(0, int(entry_latency_bars))
        self.funding_rate_per_8h = funding_rate_per_8h
        self.min_notional = min_notional
        self.size_step = size_step
        self.reject_on_min_notional = reject_on_min_notional
        self.tp_fill_mode = str(tp_fill_mode).lower()
        if self.tp_fill_mode not in {"touch", "through"}:
            self.tp_fill_mode = "touch"
        self.tp_fill_buffer_bps = max(0.0, float(tp_fill_buffer_bps))
        self.tp_execution_mode = str(tp_execution_mode).lower()
        if self.tp_execution_mode not in {"market", "limit"}:
            self.tp_execution_mode = "market"
        self.pending_entry = None

        # Entry quality filters
        self.filter_volume_confirm = bool(filter_volume_confirm)
        self.filter_volume_min_ratio = float(filter_volume_min_ratio)
        self.filter_wick_rejection = bool(filter_wick_rejection)
        self.filter_wick_min_pct = float(filter_wick_min_pct)
        self.filter_body_quality = bool(filter_body_quality)
        self.filter_body_min_ratio = float(filter_body_min_ratio)
        self.filter_body_max_ratio = float(filter_body_max_ratio)
        self.filter_atr_regime = bool(filter_atr_regime)
        self.filter_atr_min_ratio = float(filter_atr_min_ratio)
        self.filter_atr_max_ratio = float(filter_atr_max_ratio)
        self.filter_rsi_guard = bool(filter_rsi_guard)
        self.filter_rsi_ob = float(filter_rsi_ob)
        self.filter_rsi_os = float(filter_rsi_os)

        # Exit enhancements
        self.exit_vol_dryup = bool(exit_vol_dryup)
        self.exit_vol_dryup_ratio = float(exit_vol_dryup_ratio)
        self.exit_vol_dryup_lookback = int(exit_vol_dryup_lookback)
        self.exit_mom_fade = bool(exit_mom_fade)
        self.exit_mom_fade_threshold = float(exit_mom_fade_threshold)
        self.exit_mom_fade_min_bars = int(exit_mom_fade_min_bars)

        self._external_signals = None  # {timestamp: 'LONG'/'SHORT'}

    def _calculate_position_size(self, entry, sl):
        """Calculate position size based on risk.
        fixed_size_mode: uses initial_capital (no compound growth)

        FIX #1: Leverage is applied in position sizing, NOT in PnL.
        size = risk_amount / sl_distance is the leveraged notional in coins.
        PnL = price_move * size (no extra leverage multiplier).
        """
        sizing_capital = self.initial_capital if self.fixed_size_mode else self.capital
        risk_amount = sizing_capital * self.risk_per_trade
        sl_distance = abs(entry - sl)
        if sl_distance == 0:
            return 0

        # Position size in units (leveraged)
        size = risk_amount / sl_distance

        # Cap: max notional = capital * leverage * 50%
        max_notional = self.capital * self.leverage * 0.5
        max_size = max_notional / entry
        return min(size, max_size)

    def _round_down_step(self, value, step):
        """Round value down to exchange size step."""
        if step <= 0:
            return value
        return np.floor(value / step) * step

    def _record_min_notional_rejection(
        self,
        reason,
        *,
        requested_size,
        rounded_size,
        entry_price,
        candidate_size=None,
        max_notional=None,
    ):
        """Keep rejected minimum-notional attempts visible in run results."""
        requested_size = float(requested_size)
        rounded_size = float(rounded_size)
        entry_price = float(entry_price)
        if max_notional is None:
            max_notional = self.capital * self.leverage * 0.5

        rejection = {
            "reason": reason,
            "entry_price": entry_price,
            "requested_size": requested_size,
            "requested_notional": requested_size * entry_price,
            "rounded_size": rounded_size,
            "rounded_notional": rounded_size * entry_price,
            "minimum_notional": float(self.min_notional),
            "max_notional": float(max_notional),
            "reject_on_min_notional": bool(self.reject_on_min_notional),
        }
        if candidate_size is not None:
            candidate_size = float(candidate_size)
            rejection["candidate_size"] = candidate_size
            rejection["candidate_notional"] = candidate_size * entry_price
        self.entry_rejections.append(rejection)

    def _apply_size_constraints(self, size, entry_price):
        """Apply precision + min_notional constraints, return adjusted size."""
        try:
            requested_size = float(size)
            entry_price = float(entry_price)
            min_notional = float(self.min_notional)
        except (TypeError, ValueError):
            return 0.0

        if not np.isfinite(requested_size) or not np.isfinite(entry_price):
            return 0.0
        if requested_size <= 0 or entry_price <= 0:
            return 0.0

        size = self._round_down_step(requested_size, self.size_step)
        if not np.isfinite(size):
            return 0.0
        if size <= 0:
            return 0.0

        notional = size * entry_price
        if notional >= min_notional:
            return size

        max_notional = self.capital * self.leverage * 0.5
        if self.reject_on_min_notional:
            self._record_min_notional_rejection(
                "MIN_NOTIONAL_REJECTED",
                requested_size=requested_size,
                rounded_size=size,
                entry_price=entry_price,
                max_notional=max_notional,
            )
            return 0.0

        bumped_size = (min_notional + 0.5) / entry_price
        bumped_size = self._round_down_step(bumped_size, self.size_step)
        if bumped_size * entry_price < min_notional:
            bumped_size += self.size_step

        bumped_notional = bumped_size * entry_price
        if (
            not np.isfinite(bumped_size)
            or bumped_size <= 0
            or not np.isfinite(bumped_notional)
            or bumped_notional < min_notional
        ):
            self._record_min_notional_rejection(
                "MIN_NOTIONAL_UNREACHABLE_AT_SIZE_STEP",
                requested_size=requested_size,
                rounded_size=size,
                entry_price=entry_price,
                candidate_size=bumped_size,
                max_notional=max_notional,
            )
            return 0.0

        # ``requested_size`` is the risk-sized amount returned by
        # _calculate_position_size.  A minimum-notional bump may not turn
        # that risk budget into a larger position.
        if bumped_size > requested_size:
            self._record_min_notional_rejection(
                "MIN_NOTIONAL_EXCEEDS_RISK_BUDGET",
                requested_size=requested_size,
                rounded_size=size,
                entry_price=entry_price,
                candidate_size=bumped_size,
                max_notional=max_notional,
            )
            return 0.0

        # Keep the minimum-notional exception inside the same cap used by
        # _calculate_position_size, including when this helper is called
        # directly with a size that was not produced by that method.
        if not np.isfinite(max_notional) or bumped_notional > max_notional:
            self._record_min_notional_rejection(
                "MIN_NOTIONAL_EXCEEDS_MAX_NOTIONAL",
                requested_size=requested_size,
                rounded_size=size,
                entry_price=entry_price,
                candidate_size=bumped_size,
                max_notional=max_notional,
            )
            return 0.0

        return max(bumped_size, 0.0)

    def _dynamic_slippage_rate(self, price, atr):
        """Return slippage rate using fixed or ATR+spread dynamic model."""
        base = max(self.slippage, self.min_slippage)
        if self.slippage_model != "dynamic" or price <= 0 or np.isnan(price):
            return min(max(base, self.min_slippage), self.max_slippage)

        atr_component = 0.0
        if atr is not None and not np.isnan(atr) and atr > 0:
            atr_component = (atr / price) * self.slippage_atr_factor

        spread_component = max(self.spread_bps, 0.0) / 10000.0
        dynamic = base + spread_component + atr_component
        return min(max(dynamic, self.min_slippage), self.max_slippage)

    def _fill_price(self, raw_price, side, atr, is_limit=False):
        """Apply execution model to a raw price."""
        if is_limit:
            return raw_price

        slip = self._dynamic_slippage_rate(raw_price, atr)
        if side == "LONG":
            return raw_price * (1 + slip)
        return raw_price * (1 - slip)

    @staticmethod
    def _stop_market_raw_price(bar, stop_price, position_side):
        """Return executable stop-market price, including gap-through opens."""
        bar_open = float(bar["open"])
        stop_price = float(stop_price)
        if position_side == "LONG" and bar_open <= stop_price:
            return bar_open
        if position_side == "SHORT" and bar_open >= stop_price:
            return bar_open
        return stop_price

    def _fee_amount(self, size, price, is_maker=False):
        """Calculate fee with maker/taker split."""
        fee_rate = self.maker_fee_rate if is_maker else self.taker_fee_rate
        return size * price * fee_rate

    def _tp_reached(self, pos, bar):
        """Check whether TP level is fillable under selected limit policy."""
        if self.tp_fill_mode == "touch":
            if pos["side"] == "LONG":
                return bar["high"] >= pos["tp"]
            return bar["low"] <= pos["tp"]

        buffer_rate = self.tp_fill_buffer_bps / 10000.0
        if pos["side"] == "LONG":
            required_price = pos["tp"] * (1 + buffer_rate)
            return bar["high"] >= required_price

        required_price = pos["tp"] * (1 - buffer_rate)
        return bar["low"] <= required_price

    def _next_funding_time(self, ts):
        """Get next 8-hour funding timestamp."""
        ts = pd.Timestamp(ts)
        base = ts.floor("8h")
        if base <= ts:
            base += pd.Timedelta(8, unit="h")
        return base

    def _apply_funding_cost(self, ts):
        """Apply periodic funding on open position exposure."""
        if not self.position or self.funding_rate_per_8h == 0:
            return

        pos = self.position
        next_funding_ts = pos.get("next_funding_ts")
        if next_funding_ts is None:
            next_funding_ts = self._next_funding_time(pos["entry_time"])
            pos["next_funding_ts"] = next_funding_ts

        while ts >= next_funding_ts and self.position is not None:
            notional = pos["size"] * pos["entry_price"]  # size already leveraged
            rate = self.funding_rate_per_8h
            if pos["side"] == "LONG":
                funding_pnl = -notional * rate
            else:
                funding_pnl = notional * rate

            self.capital += funding_pnl
            pos["funding_paid"] = pos.get("funding_paid", 0.0) - funding_pnl
            pos["next_funding_ts"] = next_funding_ts + pd.Timedelta(8, unit="h")
            next_funding_ts = pos["next_funding_ts"]

    @staticmethod
    def _take_unreported_funding(pos):
        """Return funding since the previous ledger event exactly once.

        ``funding_paid`` is the cumulative, signed cost representation kept
        on the open position.  Funding is settled into ``self.capital`` when
        it is applied, so close rows must only report the increment that has
        not already been emitted by an earlier partial close.
        """
        cumulative = float(pos.get("funding_paid", 0.0) or 0.0)
        reported = float(pos.get("funding_paid_reported", 0.0) or 0.0)
        funding_paid = cumulative - reported
        pos["funding_paid_reported"] = cumulative
        return funding_paid

    def _position_leveraged_pnl_pct(self, side, entry_price, current_price):
        """Calculate leveraged PnL % for trigger logic."""
        if side == "LONG":
            move = (current_price - entry_price) / entry_price
        else:
            move = (entry_price - current_price) / entry_price
        return move * self.leverage * 100

    def _resolve_dual_hit(self, pos, bar):
        """Resolve same-candle SL+TP hit using selected policy."""
        if self.dual_hit_policy == "conservative":
            return "SL"
        if self.dual_hit_policy == "optimistic":
            return "TP"

        if pos["side"] == "LONG":
            sl_dist = abs(bar["open"] - pos["sl"])
            tp_dist = abs(pos["tp"] - bar["open"])
        else:
            sl_dist = abs(pos["sl"] - bar["open"])
            tp_dist = abs(bar["open"] - pos["tp"])
        return "SL" if sl_dist <= tp_dist else "TP"

    def _passes_entry_filters(self, signal_side, idx):
        """Check all entry quality filters. Returns True if entry is allowed.

        Uses precomputed arrays stored in self._f_* during run().
        Each filter is independently toggleable.
        """
        # --- Filter 1: Volume Confirmation ---
        if self.filter_volume_confirm:
            o = self._f_open[idx]
            c = self._f_close[idx]
            vol = self._f_volume[idx]
            vol_avg = self._f_vol_sma[idx]

            # Candle color must match signal direction
            candle_bullish = c > o
            if signal_side == "LONG" and not candle_bullish:
                return False
            if signal_side == "SHORT" and candle_bullish:
                return False

            # Volume must be above threshold of average
            if not np.isnan(vol_avg) and vol_avg > 0:
                if vol < vol_avg * self.filter_volume_min_ratio:
                    return False

        # --- Filter 2: Wick Rejection ---
        if self.filter_wick_rejection:
            o = self._f_open[idx]
            c = self._f_close[idx]
            h = self._f_high[idx]
            lo = self._f_low[idx]
            total_range = h - lo
            if total_range > 0:
                upper_wick = h - max(c, o)
                lower_wick = min(c, o) - lo
                if signal_side == "LONG":
                    if lower_wick < total_range * self.filter_wick_min_pct:
                        return False
                else:
                    if upper_wick < total_range * self.filter_wick_min_pct:
                        return False

        # --- Filter 3: Candle Body Quality ---
        if self.filter_body_quality:
            o = self._f_open[idx]
            c = self._f_close[idx]
            h = self._f_high[idx]
            lo = self._f_low[idx]
            total_range = h - lo
            if total_range > 0:
                body = abs(c - o)
                body_ratio = body / total_range
                # Doji: too indecisive
                if body_ratio < self.filter_body_min_ratio:
                    return False
                # Giant candle: already moved, too late
                atr_val = self._f_atr[idx]
                if (
                    body_ratio > self.filter_body_max_ratio
                    and not np.isnan(atr_val)
                    and total_range > atr_val * 1.5
                ):
                    return False

        # --- Filter 4: ATR Regime (Volatility Guard) ---
        if self.filter_atr_regime:
            atr_val = self._f_atr[idx]
            atr_avg = self._f_atr_sma[idx]
            if (
                not np.isnan(atr_val)
                and not np.isnan(atr_avg)
                and atr_avg > 0
            ):
                atr_ratio = atr_val / atr_avg
                if atr_ratio < self.filter_atr_min_ratio:
                    return False
                if atr_ratio > self.filter_atr_max_ratio:
                    return False

        # --- Filter 5: RSI Extreme Guard ---
        if self.filter_rsi_guard:
            rsi_val = self._f_rsi[idx]
            if not np.isnan(rsi_val):
                if signal_side == "LONG" and rsi_val > self.filter_rsi_ob:
                    return False
                if signal_side == "SHORT" and rsi_val < self.filter_rsi_os:
                    return False

        return True

    def _open_position(
        self,
        side,
        entry_price,
        atr,
        ts,
        signal_time=None,
        signal_bar_index=None,
        entry_bar_index=None,
    ):
        """Open position with execution + constraints applied."""
        raw_entry_price = float(entry_price)
        entry_price_adj = self._fill_price(entry_price, side, atr, is_limit=False)
        if side == "LONG":
            sl = entry_price_adj - (atr * self.sl_atr_mult)
            tp = entry_price_adj + (atr * self.tp_atr_mult)
        else:
            sl = entry_price_adj + (atr * self.sl_atr_mult)
            tp = entry_price_adj - (atr * self.tp_atr_mult)

        size = self._calculate_position_size(entry_price_adj, sl)
        size = self._apply_size_constraints(size, entry_price_adj)
        if size <= 0:
            return

        taker_fee = self._fee_amount(size, entry_price_adj, is_maker=False)
        self.capital -= taker_fee
        entry_slippage_rate = (
            abs(entry_price_adj - raw_entry_price) / raw_entry_price
            if raw_entry_price > 0
            else 0.0
        )
        self.position = {
            "side": side,
            "signal_time": signal_time,
            "signal_bar_index": signal_bar_index,
            "entry_price": entry_price_adj,
            "entry_raw_price": raw_entry_price,
            "entry_slippage_rate": entry_slippage_rate,
            "entry_bar_index": entry_bar_index,
            "entry_time": ts,
            "sl": sl,
            "tp": tp,
            "size": size,
            "initial_size": size,
            "atr": atr,
            "entry_fee": taker_fee,
            "entry_fee_remaining": taker_fee,
            "funding_paid": 0.0,
            "funding_paid_reported": 0.0,
            "next_funding_ts": self._next_funding_time(ts),
            "partial_taken": False,
            "trailing_active": False,
        }

    def _directional_pnl(self, pos, exit_price):
        """PnL in quote currency for the given exit price."""
        if pos["side"] == "LONG":
            return (exit_price - pos["entry_price"]) * pos["size"]
        return (pos["entry_price"] - exit_price) * pos["size"]

    def _close_at_market(self, pos, bar, exit_side, reason, ts):
        """Close position at bar close using market fill model."""
        exit_price = self._fill_price(
            bar["close"], exit_side, pos["atr"], is_limit=False
        )
        pnl = self._directional_pnl(pos, exit_price)
        self._close_position(exit_price, pnl, reason, ts)

    def _close_take_profit(self, pos, ts):
        """Close TP using the configured TP execution model.

        Live uses TAKE_PROFIT_MARKET, so the default is market/taker with
        adverse slippage. Legacy limit/maker behavior is available only when
        tp_execution_mode="limit" is explicitly requested.
        """
        if self.tp_execution_mode == "limit":
            exit_price = pos["tp"]
            pnl = self._directional_pnl(pos, exit_price)
            self._close_position(exit_price, pnl, "TP", ts, is_maker_exit=True)
            return

        exit_side = "SHORT" if pos["side"] == "LONG" else "LONG"
        exit_price = self._fill_price(pos["tp"], exit_side, pos["atr"], is_limit=False)
        pnl = self._directional_pnl(pos, exit_price)
        self._close_position(exit_price, pnl, "TP", ts, is_maker_exit=False)

    def _close_position(self, exit_price, pnl, reason, ts, is_maker_exit=False):
        """Close position and record trade.

        FIX #4: Removed artificial max_loss_pct cap — real losses are recorded.
        FIX #5: Capital floor at 0, not $1 — stops trading when broke.
        """
        pos = self.position

        gross_pnl = pnl
        exit_fee = self._fee_amount(pos["size"], exit_price, is_maker=is_maker_exit)
        # Funding is settled independently while the position is open; keep
        # this close cashflow separate so the signed funding amount is not
        # applied to the wallet a second time.
        capital_delta = gross_pnl - exit_fee
        entry_fee = float(pos.get("entry_fee_remaining", pos.get("entry_fee", 0.0)) or 0.0)
        pos["entry_fee_remaining"] = 0.0
        funding_paid = self._take_unreported_funding(pos)
        # Funding has already changed self.capital in _apply_funding_cost.
        # Include it in row economics without applying it to capital again.
        net_pnl = capital_delta - entry_fee - funding_paid

        # Capital before this trade for pnl_pct calculation
        capital_before = self.capital
        if capital_before <= 0:
            capital_before = self.initial_capital

        self.capital += capital_delta

        # FIX #5: Capital cannot go negative, but NO $1 floor
        if self.capital < 0:
            self.capital = 0.0

        self.trades.append(
            {
                "entry_time": pos["entry_time"],
                "exit_time": ts,
                "side": pos["side"],
                "signal_time": pos.get("signal_time"),
                "signal_bar_index": pos.get("signal_bar_index"),
                "entry_bar_index": pos.get("entry_bar_index"),
                "exit_bar_index": getattr(self, "_current_bar_idx", None),
                "timestamp_basis": "candle_open_labels",
                "entry_price": pos["entry_price"],
                "entry_raw_price": pos.get("entry_raw_price", pos["entry_price"]),
                "exit_price": exit_price,
                "size": pos["size"],
                "pnl": net_pnl,
                "net_pnl": net_pnl,
                "gross_pnl": gross_pnl,
                "capital_delta": capital_delta,
                "entry_fee": entry_fee,
                "exit_fee": exit_fee,
                "entry_slippage_rate": pos.get("entry_slippage_rate", 0.0),
                "pnl_pct": (net_pnl / capital_before) * 100,
                "pnl_pct_leveraged": self._position_leveraged_pnl_pct(
                    pos["side"], pos["entry_price"], exit_price
                ),
                "funding_paid": funding_paid,
                "reason": reason,
                "capital_after": self.capital,
            }
        )
        self.equity_curve.append({"timestamp": ts, "equity": self.capital})

        self.position = None

        # Loss streak tracking (backtest–live parity)
        if net_pnl < 0:
            self._consecutive_losses += 1
            if self._consecutive_losses >= self.loss_streak_trades:
                # Live: 3 consecutive losses → 2h pause ≈ 8 bars on 1h timeframe
                pause_bars = 8
                bar_idx = getattr(self, "_current_bar_idx", 0)
                self._pause_until_bar = bar_idx + pause_bars
                self._consecutive_losses = 0  # reset after pause triggered
        else:
            self._consecutive_losses = 0

    def _entry_rejection_summary(self):
        """Return serializable diagnostics for entries rejected by sizing."""
        reason_counts = {}
        for rejection in self.entry_rejections:
            reason = rejection["reason"]
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        return {
            "entry_rejection_count": len(self.entry_rejections),
            "entry_rejection_reasons": reason_counts,
            "entry_rejections": list(self.entry_rejections),
        }

    def _calculate_results(self):
        """Calculate backtest statistics"""
        if not self.trades:
            return {"error": "No trades", **self._entry_rejection_summary()}

        trades_df = pd.DataFrame(self.trades)

        wins = trades_df[trades_df["pnl"] > 0]
        losses = trades_df[trades_df["pnl"] < 0]

        total_pnl = self.capital - self.initial_capital
        win_rate = len(wins) / len(trades_df) * 100

        # Drawdown
        equity_df = pd.DataFrame(self.equity_curve)
        if not equity_df.empty:
            equity_df["peak"] = equity_df["equity"].cummax()
            equity_df["drawdown"] = (
                (equity_df["peak"] - equity_df["equity"]) / equity_df["peak"] * 100
            )
            max_drawdown = equity_df["drawdown"].max()
        else:
            max_drawdown = 0

        # Profit factor
        gross_profit = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 0.0
        profit_factor = (
            float("inf") if gross_loss == 0.0 and gross_profit > 0
            else (gross_profit / gross_loss if gross_loss > 0 else 0.0)
        )

        # Sharpe Ratio (annualized from DAILY returns — not 1h bars)
        # FIX #7: Sharpe cannot be positive when total PnL is negative
        sharpe_ratio = 0.0
        sortino_ratio = 0.0
        calmar_ratio = 0.0
        if not equity_df.empty and len(equity_df) > 1:
            equity_df["date"] = pd.to_datetime(equity_df["timestamp"]).dt.date
            daily_equity = equity_df.groupby("date")["equity"].last()
            daily_returns = daily_equity.pct_change().dropna()

            if len(daily_returns) > 5 and daily_returns.std() > 0:
                mean_ret = daily_returns.mean()
                std_ret = daily_returns.std()
                sharpe_ratio = (mean_ret / std_ret) * np.sqrt(365)
                # Sharpe can't be positive if we lost money overall
                if total_pnl < 0 and sharpe_ratio > 0:
                    sharpe_ratio = 0.0

                # Sortino: penalizes only downside volatility
                downside = daily_returns[daily_returns < 0]
                downside_std = downside.std() if len(downside) > 1 else std_ret
                if downside_std > 0:
                    sortino_ratio = (mean_ret / downside_std) * np.sqrt(365)
                    if total_pnl < 0 and sortino_ratio > 0:
                        sortino_ratio = 0.0

            # Calmar: annualized return / max drawdown
            if max_drawdown > 0:
                total_days = max((daily_equity.index[-1] - daily_equity.index[0]).days, 1)
                ann_return = (total_pnl / self.initial_capital) * (365 / total_days) * 100
                calmar_ratio = ann_return / max_drawdown

        # Exit quality metrics
        reason_counts = (
            trades_df["reason"].value_counts().to_dict()
            if "reason" in trades_df.columns
            else {}
        )
        core_trades = (
            trades_df[trades_df["reason"] != "PARTIAL"]
            if "reason" in trades_df.columns
            else trades_df
        )
        core_count = max(len(core_trades), 1)
        tp_hits = reason_counts.get("TP", 0)
        early_exits = reason_counts.get("EARLY", 0)
        stale_exits = reason_counts.get("STALE", 0)

        avg_holding_bars = 0.0
        if len(core_trades) > 0:
            entry_ts = pd.to_datetime(core_trades["entry_time"])
            exit_ts = pd.to_datetime(core_trades["exit_time"])
            hold_bars = ((exit_ts - entry_ts) / pd.Timedelta(15, unit="m")).clip(lower=0)
            if len(hold_bars) > 0:
                avg_holding_bars = float(np.mean(hold_bars))

        result = {
            "total_trades": len(trades_df),
            "trade_events": len(trades_df),
            "core_trades": len(core_trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "total_pnl_pct": (total_pnl / self.initial_capital) * 100,
            "final_capital": self.capital,
            "max_drawdown": max_drawdown,
            "profit_factor": profit_factor,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": round(sortino_ratio, 4),
            "calmar_ratio": round(calmar_ratio, 4),
            "avg_win": wins["pnl"].mean() if len(wins) > 0 else 0,
            "avg_loss": losses["pnl"].mean() if len(losses) > 0 else 0,
            "reason_counts": reason_counts,
            "tp_hit_rate": tp_hits / core_count,
            "early_exit_ratio": early_exits / core_count,
            "stale_exit_ratio": stale_exits / core_count,
            "avg_holding_bars": avg_holding_bars,
            "trades": trades_df,
        }
        result.update(self._entry_rejection_summary())
        return result

    def run(
        self,
        df_1h,
        *,
        decision_at=None,
        as_of=None,
        timeframe="1h",
    ):
        """Run backtest, optionally enforcing a strict candle-close cutoff.

        The cutoff-aware path validates the raw index before using it and
        processes UTC-aware candle opens.  Calls without a cutoff retain the
        legacy timestamp path.
        """
        self.capital = self.initial_capital
        self.position = None
        self.trades = []
        self.equity_curve = []
        self.entry_rejections = []
        self.pending_entry = None
        self._consecutive_losses = 0
        self._pause_until_bar = 0
        self._current_bar_idx = 0

        # Validate the raw bar order even without an explicit cutoff.  The
        # engine iterates rows as supplied, so sorting an irregular frame
        # elsewhere would hide gaps and change the strategy's clock.
        clock = validate_candle_clock(
            df_1h,
            timeframe,
            timestamp_column=None,
            decision_at=decision_at,
            as_of=as_of,
        )

        # ATR — use precomputed if available, else compute fresh
        if "atr" in df_1h.columns:
            atr_arr = df_1h["atr"].values
        else:
            atr_arr = calc_atr(df_1h["high"], df_1h["low"], df_1h["close"]).values

        # OHLCV arrays
        open_arr = df_1h["open"].values
        close_arr = df_1h["close"].values
        high_arr = df_1h["high"].values
        low_arr = df_1h["low"].values
        volume_arr = df_1h["volume"].values if "volume" in df_1h.columns else np.ones(len(df_1h))
        # Preserve legacy naive timestamps in existing diagnostic ledgers.
        # Cutoff-aware calls opt into the UTC-aware internal clock.
        ts_arr = (
            clock.bar_open_utc
            if decision_at is not None or as_of is not None
            else df_1h.index
        )
        n_bars = len(df_1h)

        # Precompute filter arrays (stored on self for _passes_entry_filters)
        self._f_open = open_arr
        self._f_close = close_arr
        self._f_high = high_arr
        self._f_low = low_arr
        self._f_volume = volume_arr
        self._f_atr = atr_arr

        # Volume SMA (20-period)
        vol_series = pd.Series(volume_arr)
        self._f_vol_sma = vol_series.rolling(20, min_periods=1).mean().values

        # ATR SMA (50-period)
        atr_series = pd.Series(atr_arr)
        self._f_atr_sma = atr_series.rolling(50, min_periods=1).mean().values

        # RSI (14-period)
        close_series = pd.Series(close_arr)
        delta = close_series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(14, min_periods=1).mean()
        avg_loss = loss.rolling(14, min_periods=1).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        self._f_rsi = (100 - (100 / (1 + rs))).values
        self._f_rsi = np.where((avg_loss.values == 0) & (avg_gain.values > 0), 100.0, self._f_rsi)
        self._f_rsi = np.where((avg_loss.values == 0) & (avg_gain.values == 0), 50.0, self._f_rsi)

        # Warmup: EMA-200 needs 200 bars to converge.
        # Adaptive: use min(200, n_bars//3) so short test data still works.
        ideal_warmup = min(200, max(60, n_bars // 3))
        valid_mask = ~np.isnan(atr_arr)
        if valid_mask.any():
            first_valid_idx = int(np.argmax(valid_mask))
            start_idx = max(ideal_warmup, first_valid_idx + 1)
        else:
            start_idx = ideal_warmup



        for i in range(start_idx, n_bars):
            ts = ts_arr[i]
            self._current_bar_idx = i

            bar = {
                "open": open_arr[i],
                "high": high_arr[i],
                "low": low_arr[i],
                "close": close_arr[i],
            }

            self.equity_curve.append({"timestamp": ts, "equity": self.capital})

            # FIX #5: Stop trading if capital is depleted
            if self.capital <= 0:
                break

            # Check exit for open position
            closed_this_bar = False
            if self.position is not None:
                had_position = True
                self._apply_funding_cost(ts)
                self._check_exit(bar, ts, i)
                closed_this_bar = had_position and self.position is None

            # Signal reversal: close position on opposing signal (3+ bars)
            if self.position is not None and self._external_signals is not None:
                prev_idx = i - 1
                if prev_idx >= 0:
                    prev_ts = ts_arr[prev_idx]
                    sig = self._external_signals.get(prev_ts)
                    pos = self.position
                    if (
                        sig is not None
                        and pos.get("bars_in_trade", 0) >= 3
                        and sig != pos["side"]
                    ):
                        market_exit_side = (
                            "SHORT" if pos["side"] == "LONG" else "LONG"
                        )
                        self._close_at_market(
                            pos, bar, market_exit_side, "REVERSAL", ts
                        )
                        closed_this_bar = True

            # While a position is open, skip entries/signals.
            if self.position is not None:
                continue

            # Check pending entry
            if self.pending_entry is not None:
                if i >= self.pending_entry["entry_idx"]:
                    self._open_position(
                        self.pending_entry["side"],
                        open_arr[i],
                        self.pending_entry["atr"],
                        ts,
                        signal_time=self.pending_entry.get("signal_time"),
                        signal_bar_index=self.pending_entry.get("signal_bar_index"),
                        entry_bar_index=i,
                    )
                    self.pending_entry = None
                    # The pending order is executable at this candle's open;
                    # include this candle in the single canonical SL/TP path.
                    self._check_exit(bar, ts, i)
                continue

            # After a close, do not generate/open a fresh signal on same bar.
            if closed_this_bar:
                continue

            # === SIGNAL GENERATION (closed candle, no look-ahead) ===
            idx = i - 1
            if idx < (start_idx - 1):
                continue

            atr = atr_arr[idx]
            if np.isnan(atr):
                continue

            # === SIGNAL LOOKUP (external signals dict) ===
            if self._external_signals is not None:
                prev_ts = ts_arr[idx]
                signal_side = self._external_signals.get(prev_ts)
            else:
                signal_side = None

            if signal_side is None:
                continue

            # === LOSS STREAK PAUSE (live parity) ===
            if i < self._pause_until_bar:
                continue

            # === ENTRY QUALITY FILTERS ===
            if not self._passes_entry_filters(signal_side, idx):
                continue

            entry_idx = i + self.entry_latency_bars
            if entry_idx >= n_bars:
                continue

            if entry_idx == i:
                self._open_position(
                    signal_side,
                    open_arr[i],
                    atr,
                    ts,
                    signal_time=ts_arr[idx],
                    signal_bar_index=idx,
                    entry_bar_index=i,
                )
                # The next-open fill is executable before this candle's
                # intrabar path, so process its SL/TP path exactly once.
                self._check_exit(bar, ts, i)
            else:
                self.pending_entry = {
                    "side": signal_side,
                    "atr": atr,
                    "entry_idx": entry_idx,
                    "signal_time": ts_arr[idx],
                    "signal_bar_index": idx,
                }

        # Close any remaining position at end of data
        if self.position is not None:
            final_ts = ts_arr[-1]
            self._apply_funding_cost(final_ts)
            final_bar_close = close_arr[-1]
            exit_side = "SHORT" if self.position["side"] == "LONG" else "LONG"
            exit_price = self._fill_price(
                final_bar_close, exit_side, self.position["atr"], is_limit=False
            )
            if self.position["side"] == "LONG":
                pnl = (exit_price - self.position["entry_price"]) * self.position[
                    "size"
                ]
            else:
                pnl = (self.position["entry_price"] - exit_price) * self.position[
                    "size"
                ]
            self._close_position(exit_price, pnl, "EOD", final_ts)

        return self._calculate_results()

    def _check_exit(self, bar, ts, bar_idx=0):
        """Exit management with deterministic event ordering.

        Event order per bar (realism-first):
        1) Intrabar hard exits (SL/TP)
        2) Close-based forced exits (MAX_TIME/RETRACE/EARLY/STALE)
        3) Position management updates (partial, BE, trailing) for next bars
        """
        pos = self.position
        if pos is None:
            return

        current_pnl_pct = self._position_leveraged_pnl_pct(
            pos["side"], pos["entry_price"], bar["close"]
        )

        if "highest_pnl" not in pos:
            pos["highest_pnl"] = 0.0
            pos["bars_in_trade"] = 0
            pos["highest_price"] = pos["entry_price"]
        if "lowest_pnl" not in pos:
            pos["lowest_pnl"] = 0.0
        if "partial_taken" not in pos:
            pos["partial_taken"] = False
        if "trailing_active" not in pos:
            pos["trailing_active"] = False

        pos["highest_pnl"] = max(pos["highest_pnl"], current_pnl_pct)
        pos["lowest_pnl"] = min(pos["lowest_pnl"], current_pnl_pct)
        pos["bars_in_trade"] = pos.get("bars_in_trade", 0) + 1

        if pos["side"] == "LONG":
            pos["highest_price"] = max(
                pos.get("highest_price", pos["entry_price"]), bar["high"]
            )
        else:
            pos["highest_price"] = min(
                pos.get("highest_price", pos["entry_price"]), bar["low"]
            )

        market_exit_side = "SHORT" if pos["side"] == "LONG" else "LONG"

        # ------------------------------------------------------------------
        # 1) HARD EXITS (intrabar): SL/TP takes precedence over all soft exits
        # ------------------------------------------------------------------
        sl_reason = "TS" if pos.get("trailing_active", False) else "SL"

        if pos["side"] == "LONG":
            sl_hit = bar["low"] <= pos["sl"]
            tp_hit = self._tp_reached(pos, bar)
        else:
            sl_hit = bar["high"] >= pos["sl"]
            tp_hit = self._tp_reached(pos, bar)

        if sl_hit and tp_hit:
            first_hit = self._resolve_dual_hit(pos, bar)
            if first_hit == "SL":
                # SL is a market order — apply slippage against us
                sl_exit_side = "SHORT" if pos["side"] == "LONG" else "LONG"
                raw_stop = self._stop_market_raw_price(bar, pos["sl"], pos["side"])
                exit_price = self._fill_price(raw_stop, sl_exit_side, pos["atr"], is_limit=False)
                pnl = self._directional_pnl(pos, exit_price)
                self._close_position(exit_price, pnl, sl_reason, ts)
            else:
                self._close_take_profit(pos, ts)
            return

        if sl_hit:
            # SL is a market order — apply slippage against us
            sl_exit_side = "SHORT" if pos["side"] == "LONG" else "LONG"
            raw_stop = self._stop_market_raw_price(bar, pos["sl"], pos["side"])
            exit_price = self._fill_price(raw_stop, sl_exit_side, pos["atr"], is_limit=False)
            pnl = self._directional_pnl(pos, exit_price)
            self._close_position(exit_price, pnl, sl_reason, ts)
            return

        if tp_hit:
            self._close_take_profit(pos, ts)
            return

        # ------------------------------------------------------------------
        # 2) SOFT/CLOSE EXITS
        # ------------------------------------------------------------------
        if pos["bars_in_trade"] >= self.max_bars:
            self._close_at_market(pos, bar, market_exit_side, "MAX_TIME", ts)
            return

        if pos["highest_pnl"] >= self.retrace_trigger:
            if pos["side"] == "LONG":
                retrace_pct = (
                    (pos["highest_price"] - bar["close"]) / pos["highest_price"] * 100
                )
            else:
                retrace_pct = (
                    (bar["close"] - pos["highest_price"]) / pos["highest_price"] * 100
                )

            if retrace_pct >= self.retrace_exit_pct:
                self._close_at_market(pos, bar, market_exit_side, "RETRACE", ts)
                return

        # Conservative stale exit: no meaningful MFE and still below profit floor.
        stale_floor_pct = self.stale_min_profit * 100.0
        if (
            self.stale_timeout_bars > 0
            and pos["bars_in_trade"] >= self.stale_timeout_bars
            and pos["highest_pnl"] < stale_floor_pct
            and current_pnl_pct < stale_floor_pct
        ):
            self._close_at_market(pos, bar, market_exit_side, "STALE", ts)
            return

        # Volume dry-up exit: momentum dying while in profit
        if self.exit_vol_dryup and current_pnl_pct > 0:
            lookback = self.exit_vol_dryup_lookback
            if bar_idx >= lookback + 20:
                recent_vol = np.mean(
                    self._f_volume[bar_idx - lookback + 1 : bar_idx + 1]
                )
                avg_vol = self._f_vol_sma[bar_idx]
                if (
                    not np.isnan(avg_vol)
                    and avg_vol > 0
                    and recent_vol < avg_vol * self.exit_vol_dryup_ratio
                ):
                    self._close_at_market(
                        pos, bar, market_exit_side, "VOL_DRYUP", ts
                    )
                    return

        # Momentum fade exit: price stalling, no movement
        if self.exit_mom_fade and pos["bars_in_trade"] >= self.exit_mom_fade_min_bars:
            lookback = min(5, pos["bars_in_trade"])
            if bar_idx >= lookback:
                price_ago = self._f_close[bar_idx - lookback]
                if price_ago > 0:
                    price_change = abs(bar["close"] - price_ago) / price_ago
                    if price_change < self.exit_mom_fade_threshold:
                        self._close_at_market(
                            pos, bar, market_exit_side, "MOM_FADE", ts
                        )
                        return

        # ------------------------------------------------------------------
        # 3) POSITION MANAGEMENT UPDATES (effective from next bar)
        # ------------------------------------------------------------------

        if current_pnl_pct >= self.partial_close_pct and not pos.get(
            "partial_taken", False
        ):
            partial_fraction = min(max(float(self.partial_size), 0.0), 1.0)
            partial_size = pos["size"] * partial_fraction
            if partial_size >= pos["size"] * 0.999:
                self._close_at_market(pos, bar, market_exit_side, "PARTIAL", ts)
                return
            if partial_size <= 0:
                partial_size = 0.0

            if partial_size > 0:
                exit_price = self._fill_price(
                    bar["close"], market_exit_side, pos["atr"], is_limit=False
                )

                if pos["side"] == "LONG":
                    gross_partial_pnl = (exit_price - pos["entry_price"]) * partial_size
                else:
                    gross_partial_pnl = (pos["entry_price"] - exit_price) * partial_size

                exit_fee = self._fee_amount(partial_size, exit_price, is_maker=False)
                # The wallet receives this close cashflow; funding settled on
                # the open position is reported separately below.
                capital_delta = gross_partial_pnl - exit_fee
                open_size_before_partial = max(float(pos["size"]), 1e-12)
                fee_fraction = min(max(partial_size / open_size_before_partial, 0.0), 1.0)
                entry_fee_portion = float(pos.get("entry_fee_remaining", 0.0) or 0.0) * fee_fraction
                pos["entry_fee_remaining"] = max(
                    float(pos.get("entry_fee_remaining", 0.0) or 0.0) - entry_fee_portion,
                    0.0,
                )
                funding_paid = self._take_unreported_funding(pos)
                # Funding is already reflected in the wallet by
                # _apply_funding_cost; subtract the newly settled amount in
                # the row only, so it is not charged twice.
                net_partial_pnl = capital_delta - entry_fee_portion - funding_paid
                capital_before_partial = self.capital
                self.capital += capital_delta
                pos["size"] -= partial_size
                pos["partial_taken"] = True
                self.equity_curve.append({"timestamp": ts, "equity": self.capital})

                self.trades.append(
                    {
                        "entry_time": pos["entry_time"],
                        "exit_time": ts,
                        "side": pos["side"],
                        "signal_time": pos.get("signal_time"),
                        "signal_bar_index": pos.get("signal_bar_index"),
                        "entry_bar_index": pos.get("entry_bar_index"),
                        "entry_price": pos["entry_price"],
                        "entry_raw_price": pos.get("entry_raw_price", pos["entry_price"]),
                        "exit_price": exit_price,
                        "size": partial_size,
                        "pnl": net_partial_pnl,
                        "net_pnl": net_partial_pnl,
                        "gross_pnl": gross_partial_pnl,
                        "capital_delta": capital_delta,
                        "entry_fee": entry_fee_portion,
                        "exit_fee": exit_fee,
                        "entry_slippage_rate": pos.get("entry_slippage_rate", 0.0),
                        "pnl_pct": (net_partial_pnl / max(capital_before_partial, 1e-9))
                        * 100,
                        "pnl_pct_leveraged": self._position_leveraged_pnl_pct(
                            pos["side"], pos["entry_price"], exit_price
                        ),
                        "funding_paid": funding_paid,
                        "reason": "PARTIAL",
                        "timestamp_basis": "candle_open_labels",
                        "exit_bar_index": getattr(self, "_current_bar_idx", None),
                        "capital_after": self.capital,
                    }
                )

        if pos["highest_pnl"] >= self.trail_start:
            if pos["highest_pnl"] >= 5.0:
                trail_mult = self.trail_mult_high
            elif pos["highest_pnl"] >= 3.0:
                trail_mult = self.trail_mult_mid
            else:
                trail_mult = self.trail_mult_low

            trail_distance = pos["atr"] * trail_mult
            if pos["side"] == "LONG":
                new_sl = max(pos["sl"], bar["close"] - trail_distance)
            else:
                new_sl = min(pos["sl"], bar["close"] + trail_distance)

            if abs(new_sl - pos["sl"]) > 1e-12:
                pos["sl"] = new_sl
                pos["trailing_active"] = True


# =============================================================================
# OPTIMIZATION PRESETS
# =============================================================================
OPTIMIZATION_PRESETS = {
    "ORIGINAL": {
        # TradingLab video defaults (T3 + WAE + 200 EMA)
        "ema_period": 200,
        "t3_period": 8,
        "t3_vfactor": 0.7,
        "wae_fast": 20,
        "wae_slow": 40,
        "wae_bb_period": 20,
        "wae_bb_mult": 2.0,
        "wae_strength_mult": 1.0,
        "sl_atr_mult": 2.0,
        "tp_atr_mult": 3.0,
        "partial_close_pct": 5.0,
        "max_bars": 36,
        "stale_timeout_bars": 18,
        "early_bars": 0,  # Disabled — let the trade play out
        "early_pnl_threshold": -5.0,
    },
}


# =============================================================================
# COMPARISON RUNNER
# =============================================================================
def run_comparison(df_1h, presets=None, n_splits=4):
    """Run all presets through walk-forward and compare"""
    if presets is None:
        presets = OPTIMIZATION_PRESETS

    all_results = {}
    total_bars = len(df_1h)
    split_size = total_bars // n_splits

    for name, params in presets.items():
        period_results = []

        for i in range(1, n_splits):
            test_start = i * split_size
            test_end = (i + 1) * split_size if i < n_splits - 1 else total_bars
            test_df = df_1h.iloc[test_start:test_end].copy()

            bt = OptimizedBacktest(
                initial_capital=100.0,
                fixed_size_mode=True,
                fee_rate=0.001,
                slippage=0.0005,
                **params,
            )
            result = bt.run(test_df)
            if "error" not in result:
                period_results.append(result)

        if period_results:
            all_trades = pd.concat(
                [r["trades"] for r in period_results], ignore_index=True
            )
            wins = all_trades[all_trades["pnl"] > 0]
            losses = all_trades[all_trades["pnl"] <= 0]

            longs = all_trades[all_trades["side"] == "LONG"]
            shorts = all_trades[all_trades["side"] == "SHORT"]
            long_wins = longs[longs["pnl"] > 0] if len(longs) > 0 else pd.DataFrame()
            short_wins = (
                shorts[shorts["pnl"] > 0] if len(shorts) > 0 else pd.DataFrame()
            )

            gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 0.01

            all_results[name] = {
                "total_trades": len(all_trades),
                "win_rate": len(wins) / len(all_trades) * 100
                if len(all_trades) > 0
                else 0,
                "total_pnl_pct": sum(r["total_pnl_pct"] for r in period_results),
                "profit_factor": wins["pnl"].sum() / gross_loss
                if gross_loss > 0
                else float("inf"),
                "max_drawdown": max(r["max_drawdown"] for r in period_results),
                "avg_win": wins["pnl"].mean() if len(wins) > 0 else 0,
                "avg_loss": losses["pnl"].mean() if len(losses) > 0 else 0,
                "rr_ratio": abs(wins["pnl"].mean() / losses["pnl"].mean())
                if len(losses) > 0 and len(wins) > 0
                else 0,
                "long_trades": len(longs),
                "long_wr": len(long_wins) / len(longs) * 100 if len(longs) > 0 else 0,
                "long_pnl": longs["pnl"].sum() if len(longs) > 0 else 0,
                "short_trades": len(shorts),
                "short_wr": len(short_wins) / len(shorts) * 100
                if len(shorts) > 0
                else 0,
                "short_pnl": shorts["pnl"].sum() if len(shorts) > 0 else 0,
                "exit_reasons": all_trades["reason"].value_counts().to_dict(),
                "per_period": [
                    {
                        "trades": r["total_trades"],
                        "wr": r["win_rate"],
                        "pnl_pct": r["total_pnl_pct"],
                        "dd": r["max_drawdown"],
                    }
                    for r in period_results
                ],
                "trades_df": all_trades,
            }

    return all_results


def print_comparison_table(results):
    """Formatted A/B comparison table"""

    print("\n" + "=" * 120)
    print("OPTIMIZATION A/B COMPARISON (Walk-Forward, 3 OOS Periods)")
    print("=" * 120)

    header = f"{'Preset':<18} {'Trades':>6} {'WR%':>6} {'PnL%':>8} {'PF':>6} {'DD%':>6} {'AvgW':>7} {'AvgL':>7} {'R:R':>5} {'L':>4} {'LWR':>5} {'S':>4} {'SWR':>5}"
    print(header)
    print("-" * 120)

    baseline = results.get("A_baseline", {})
    baseline_wr = baseline.get("win_rate", 0)
    baseline_pnl = baseline.get("total_pnl_pct", 0)

    for name, r in results.items():
        # Mark improvements
        better_wr = r["win_rate"] > baseline_wr + 1
        better_pnl = r["total_pnl_pct"] > baseline_pnl * 1.05
        marker = ""
        if name != "A_baseline":
            if better_wr and better_pnl:
                marker = " ** WINNER"
            elif better_wr:
                marker = " + WR"
            elif better_pnl:
                marker = " + PnL"

        print(
            f"{name:<18} {r['total_trades']:>6} {r['win_rate']:>5.1f}% {r['total_pnl_pct']:>+7.1f}% "
            f"{r['profit_factor']:>6.2f} {r['max_drawdown']:>5.1f}% "
            f"{r['avg_win']:>7.2f} {r['avg_loss']:>7.2f} {r['rr_ratio']:>5.2f} "
            f"{r['long_trades']:>4} {r['long_wr']:>4.0f}% "
            f"{r['short_trades']:>4} {r['short_wr']:>4.0f}%{marker}"
        )

    # Exit reason comparison
    print("\n" + "=" * 120)
    print("EXIT REASONS COMPARISON")
    print("=" * 120)

    reasons = ["TP", "TS", "SL", "MAX_TIME", "EARLY", "BE", "RETRACE", "STALE"]
    header2 = f"{'Preset':<18} " + " ".join(f"{r:>8}" for r in reasons)
    print(header2)
    print("-" * 120)

    for name, r in results.items():
        exits = r["exit_reasons"]
        vals = " ".join(f"{exits.get(reason, 0):>8}" for reason in reasons)
        print(f"{name:<18} {vals}")

    # Per-period consistency
    print("\n" + "=" * 120)
    print("PER-PERIOD CONSISTENCY (WR% | PnL%)")
    print("=" * 120)

    for name, r in results.items():
        periods = r["per_period"]
        period_strs = [
            f"P{i + 1}: {p['wr']:.0f}%|{p['pnl_pct']:+.0f}%"
            for i, p in enumerate(periods)
        ]
        consistent = all(p["wr"] >= 55 for p in periods)
        flag = " [CONSISTENT]" if consistent else " [UNSTABLE]"
        print(f"  {name:<18} {' | '.join(period_strs)}{flag}")

    # Long vs Short PnL breakdown
    print("\n" + "=" * 120)
    print("LONG vs SHORT PnL BREAKDOWN")
    print("=" * 120)

    for name, r in results.items():
        l_pnl = r.get("long_pnl", 0)
        s_pnl = r.get("short_pnl", 0)
        total = l_pnl + s_pnl
        l_pct = (l_pnl / total * 100) if total != 0 else 0
        s_pct = (s_pnl / total * 100) if total != 0 else 0
        print(
            f"  {name:<18} LONG: ${l_pnl:>8.2f} ({l_pct:>5.1f}%) | SHORT: ${s_pnl:>8.2f} ({s_pct:>5.1f}%)"
        )


# =============================================================================
# MAIN
if __name__ == "__main__":
    import sys
    from collections import Counter

    # Check for BTC argument
    symbol = "BTC" if len(sys.argv) > 1 and sys.argv[1].upper() == "BTC" else "SOL"

    data_dir = Path("data") / "historical"
    try:
        data_path = resolve_historical_path(symbol, data_dir, "1h")
        df_1h = load_historical_ohlcv(symbol, data_dir, "1h", index=True)
        print(f"Data loaded: {data_path}")
        print(
            f"Range: {df_1h.index[0]} -> {df_1h.index[-1]} ({len(df_1h)} bars, {(df_1h.index[-1] - df_1h.index[0]).days} days)"
        )
    except FileNotFoundError:
        print(f"ERROR: {symbol}USDT_1h parquet/csv not found!")
        sys.exit(1)

    # =========================================================================
    # ALL PRESETS COMPARISON
    # =========================================================================
    print("\n" + "=" * 100)
    print("OPTIMIZATION PRESETS COMPARISON (Direct Backtest)")
    print("=" * 100)

    header = f"{'Preset':<18} {'Trades':>6} {'WR%':>6} {'PnL%':>9} {'DD%':>6} {'Sharpe':>6} {'STALE':>6} {'SL':>4} {'EARLY':>6} {'TP':>4}"
    print(header)
    print("-" * 100)

    best_pnl = -float("inf")
    best_preset = ""
    all_results = {}

    for name, params in OPTIMIZATION_PRESETS.items():
        bt = OptimizedBacktest(fixed_size_mode=True, **params)
        result = bt.run(df_1h)

        # Count loss reasons
        losses = [t for t in bt.trades if t["pnl"] < 0]
        wins = [t for t in bt.trades if t["pnl"] > 0]

        stale = sum(1 for t in losses if t["reason"] == "STALE")
        sl = sum(1 for t in losses if t["reason"] == "SL")
        early = sum(1 for t in losses if t["reason"] == "EARLY")
        tp = sum(1 for t in wins if t["reason"] == "TP")

        # Store results
        all_results[name] = {
            "result": result,
            "trades": bt.trades,
            "stale": stale,
            "sl": sl,
            "early": early,
            "tp": tp,
        }

        if result["total_pnl_pct"] > best_pnl:
            best_pnl = result["total_pnl_pct"]
            best_preset = name

        marker = " **" if name == "I_data_driven" else ""
        sharpe = result.get("sharpe_ratio", 0)
        print(
            f"{name:<18} {result['total_trades']:>6} {result['win_rate']:>5.1f}% {result['total_pnl_pct']:>+8.1f}% {result['max_drawdown']:>5.1f}% {sharpe:>6.2f} {stale:>6} {sl:>4} {early:>6} {tp:>4}{marker}"
        )

    print("-" * 100)
    if best_preset:
        print(f"BEST: {best_preset} with {best_pnl:+.1f}% PnL")
    else:
        print("BEST: no valid preset")

    # =========================================================================
    # DETAILED ANALYSIS OF BEST PRESET
    # =========================================================================
    if not best_preset:
        sys.exit(0)

    print("\n" + "=" * 100)
    print(f"DETAILED ANALYSIS: {best_preset}")
    print("=" * 100)

    best_data = all_results[best_preset]
    result = best_data["result"]
    trades = best_data["trades"]

    print(f"\nPerformance:")
    print(f"  Trades: {result['total_trades']}")
    print(f"  Win Rate: {result['win_rate']:.1f}%")
    print(f"  PnL: {result['total_pnl_pct']:+.1f}%")
    print(f"  Max Drawdown: {result['max_drawdown']:.1f}%")
    print(f"  Sharpe Ratio: {result.get('sharpe_ratio', 0):.2f}")
    print(f"  Profit Factor: {result.get('profit_factor', 0):.2f}")
    print(f"  Final Balance: ${100 + result['total_pnl_pct']:.2f}")

    losses = [t for t in trades if t["pnl"] < 0]
    wins = [t for t in trades if t["pnl"] > 0]

    print(f"\nLoss Breakdown:")
    print(f"  Total Losing Trades: {len(losses)}")
    print(f"  Total Loss: ${sum(t['pnl'] for t in losses):.2f}")

    longs = [t for t in losses if t["side"] == "LONG"]
    shorts = [t for t in losses if t["side"] == "SHORT"]
    print(f"  LONG losses: {len(longs)} (${sum(t['pnl'] for t in longs):.2f})")
    print(f"  SHORT losses: {len(shorts)} (${sum(t['pnl'] for t in shorts):.2f})")

    reasons = Counter(t["reason"] for t in losses)
    print("\nBy Reason:")
    for r, c in reasons.most_common():
        subset = [t for t in losses if t["reason"] == r]
        print(f"  {r}: {c} trades, ${sum(t['pnl'] for t in subset):.2f}")

    # Export ALL trades to CSV (not just losses)
    all_trades_file = f"analysis/all_trades_{best_preset}.csv"
    with open(all_trades_file, "w") as f:
        # Header with all trade info
        f.write(
            "entry_time,exit_time,side,entry_price,exit_price,size,pnl,pnl_pct,reason,capital_after\n"
        )
        for t in sorted(trades, key=lambda x: x["entry_time"]):
            f.write(
                f"{t['entry_time']},{t['exit_time']},{t['side']},{t['entry_price']:.4f},{t['exit_price']:.4f},{t['size']:.4f},{t['pnl']:.2f},{t['pnl_pct']:.2f}%,{t['reason']},{t['capital_after']:.2f}\n"
            )
    print(f"\nExported ALL {len(trades)} trades to: {all_trades_file}")
