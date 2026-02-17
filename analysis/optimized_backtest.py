# -*- coding: utf-8 -*-
"""
Optimized Backtest Engine
=========================
Strategy: T3 + WAE + EMA (TradingLab original)
Indicators imported from strategy/ (shared with live bot).

Features:
- Exit management: SL/TP, trailing stop, breakeven, partial close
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

from strategy.indicators import calc_ema, calc_t3, calc_atr, calc_wae  # noqa: E402
from strategy.signal import generate_signal, check_wae_exit  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def precompute_indicators(df_15m):
    """Pre-compute ATR (fixed period=14) for fast parquet loading.

    T3, WAE, EMA are computed per-backtest run since their
    parameters are optimizable.
    """
    df = df_15m.copy()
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
        # --- Indicator parameters (optimizable) ---
        ema_period=200,
        t3_period=8,
        t3_vfactor=0.7,
        wae_fast=20,
        wae_slow=40,
        wae_bb_period=20,
        wae_bb_mult=2.0,
        wae_strength_mult=1.0,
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
        max_bars=40,
        stale_timeout_bars=0,
        stale_min_profit=0.005,
        early_bars=4,
        early_pnl_threshold=-1.0,
        max_risk_cap=0.20,
        loss_streak_trades=5,
        loss_streak_pnl_pct=-22,
        retrace_trigger=3.0,
        retrace_exit_pct=5.0,
        breakeven_trigger=4.0,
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
        **kwargs,  # Backward compat: ignore unknown params
    ):
        # Core
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.fixed_size_mode = fixed_size_mode
        self.position = None
        self.trades = []
        self.equity_curve = []

        # Indicator parameters
        self.ema_period = int(ema_period)
        self.t3_period = int(t3_period)
        self.t3_vfactor = float(t3_vfactor)
        self.wae_fast = int(wae_fast)
        self.wae_slow = int(wae_slow)
        self.wae_bb_period = int(wae_bb_period)
        self.wae_bb_mult = float(wae_bb_mult)
        self.wae_strength_mult = float(wae_strength_mult)
        self.wae_exit_enabled = bool(kwargs.get("wae_exit_enabled", True))

        # SL/TP & fees
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.risk_per_trade = risk_per_trade
        self.fee_rate = fee_rate
        self.maker_fee_rate = (
            float(maker_fee_rate) if maker_fee_rate is not None else float(fee_rate) / 2
        )
        self.taker_fee_rate = (
            float(taker_fee_rate) if taker_fee_rate is not None else float(fee_rate) / 2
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
        self.early_bars = early_bars
        self.early_pnl_threshold = early_pnl_threshold
        self.max_risk_cap = max_risk_cap
        self.loss_streak_trades = loss_streak_trades
        self.loss_streak_pnl_pct = loss_streak_pnl_pct
        self.retrace_trigger = retrace_trigger
        self.retrace_exit_pct = retrace_exit_pct
        self.breakeven_trigger = breakeven_trigger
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
        self.pending_entry = None
        self._wae_arr = None  # Set during run() for WAE exit checks
        self._external_signals = None  # {timestamp: 'LONG'/'SHORT'}
        self._strategy_rules = None  # ML-discovered strategy rules dict
        self._rule_param_overrides = None  # Optimizer threshold overrides

    def _calculate_position_size(self, entry, sl):
        """Calculate position size based on risk.
        fixed_size_mode: uses initial_capital (no compound growth)
        """
        sizing_capital = self.initial_capital if self.fixed_size_mode else self.capital
        risk_amount = sizing_capital * self.risk_per_trade
        sl_distance = abs(entry - sl)
        if sl_distance == 0:
            return 0

        # Position size in units
        size = (risk_amount / sl_distance) / self.leverage

        # Cap at 50% of current capital
        max_size = (self.capital * 0.5) / entry
        return min(size, max_size)

    def _round_down_step(self, value, step):
        """Round value down to exchange size step."""
        if step <= 0:
            return value
        return np.floor(value / step) * step

    def _apply_size_constraints(self, size, entry_price):
        """Apply precision + min_notional constraints, return adjusted size."""
        if size <= 0 or entry_price <= 0:
            return 0.0

        size = self._round_down_step(size, self.size_step)
        if size <= 0:
            return 0.0

        notional = size * entry_price
        if notional >= self.min_notional:
            return size

        if self.reject_on_min_notional:
            return 0.0

        bumped_size = (self.min_notional + 0.5) / entry_price
        bumped_size = self._round_down_step(bumped_size, self.size_step)
        if bumped_size * entry_price < self.min_notional:
            bumped_size += self.size_step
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
            base += pd.Timedelta(hours=8)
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
            notional = pos["size"] * pos["entry_price"] * self.leverage
            rate = self.funding_rate_per_8h
            if pos["side"] == "LONG":
                funding_pnl = -notional * rate
            else:
                funding_pnl = notional * rate

            self.capital += funding_pnl
            pos["funding_paid"] = pos.get("funding_paid", 0.0) - funding_pnl
            pos["next_funding_ts"] = next_funding_ts + pd.Timedelta(hours=8)
            next_funding_ts = pos["next_funding_ts"]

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

    def _open_position(self, side, entry_price, atr, ts):
        """Open position with execution + constraints applied."""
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
        self.position = {
            "side": side,
            "entry_price": entry_price_adj,
            "entry_time": ts,
            "sl": sl,
            "tp": tp,
            "size": size,
            "atr": atr,
            "funding_paid": 0.0,
            "next_funding_ts": self._next_funding_time(ts),
        }

    def _close_position(self, exit_price, pnl, reason, ts, is_maker_exit=False):
        """Close position and record trade"""
        pos = self.position

        # Apply exit fee
        fee = self._fee_amount(pos["size"], exit_price, is_maker=is_maker_exit)
        pnl -= fee

        # === PER-TRADE MAX LOSS CAP (prevent account wipe) ===
        max_loss = self.capital * self.max_loss_pct
        if pnl < -max_loss:
            pnl = -max_loss

        self.capital += pnl

        # === ZERO-BALANCE PROTECTION ===
        if self.capital < 1.0:
            self.capital = 1.0

        # pnl_pct: relative to capital BEFORE this trade (not initial_capital)
        capital_before = self.capital - pnl  # capital was already updated above
        if capital_before <= 0:
            capital_before = self.initial_capital

        self.trades.append(
            {
                "entry_time": pos["entry_time"],
                "exit_time": ts,
                "side": pos["side"],
                "entry_price": pos["entry_price"],
                "exit_price": exit_price,
                "size": pos["size"],
                "pnl": pnl,
                "pnl_pct": (pnl / capital_before) * 100,
                "pnl_pct_leveraged": self._position_leveraged_pnl_pct(
                    pos["side"], pos["entry_price"], exit_price
                ),
                "funding_paid": pos.get("funding_paid", 0.0),
                "reason": reason,
                "capital_after": self.capital,
            }
        )

        self.position = None

    def _calculate_results(self):
        """Calculate backtest statistics"""
        if not self.trades:
            return {"error": "No trades"}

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
        gross_profit = wins["pnl"].sum() if len(wins) > 0 else 0
        gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 0.01
        profit_factor = gross_profit / gross_loss

        # Sharpe Ratio (annualized from DAILY returns — not 15m bars)
        sharpe_ratio = 0.0
        if not equity_df.empty and len(equity_df) > 1:
            equity_df["date"] = pd.to_datetime(equity_df["timestamp"]).dt.date
            daily_equity = equity_df.groupby("date")["equity"].last()
            daily_returns = daily_equity.pct_change().dropna()
            if len(daily_returns) > 5 and daily_returns.std() > 0:
                sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(
                    365
                )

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
            hold_bars = ((exit_ts - entry_ts) / pd.Timedelta(minutes=15)).clip(lower=0)
            if len(hold_bars) > 0:
                avg_holding_bars = float(np.mean(hold_bars))

        return {
            "total_trades": len(trades_df),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "total_pnl_pct": (total_pnl / self.initial_capital) * 100,
            "final_capital": self.capital,
            "max_drawdown": max_drawdown,
            "profit_factor": profit_factor,
            "sharpe_ratio": sharpe_ratio,
            "avg_win": wins["pnl"].mean() if len(wins) > 0 else 0,
            "avg_loss": losses["pnl"].mean() if len(losses) > 0 else 0,
            "reason_counts": reason_counts,
            "tp_hit_rate": tp_hits / core_count,
            "early_exit_ratio": early_exits / core_count,
            "stale_exit_ratio": stale_exits / core_count,
            "avg_holding_bars": avg_holding_bars,
            "trades": trades_df,
        }

    def run(self, df_15m):
        """Run backtest with original T3 + WAE + EMA strategy."""
        self.pending_entry = None

        # Compute indicators with instance parameters
        c15 = df_15m["close"]
        h15 = df_15m["high"]
        l15 = df_15m["low"]

        if "t3" in df_15m.columns:
            t3_arr = df_15m["t3"].values
        else:
            t3_arr = calc_t3(c15, p=self.t3_period, v=self.t3_vfactor).values

        if "wae" in df_15m.columns and "wae_exp" in df_15m.columns:
            wae_arr = df_15m["wae"].values
            exp_arr = df_15m["wae_exp"].values
        else:
            wae_raw, exp_raw = calc_wae(
                c15,
                f=self.wae_fast,
                s=self.wae_slow,
                bp=self.wae_bb_period,
                bm=self.wae_bb_mult,
            )
            wae_arr = wae_raw.values
            exp_arr = exp_raw.values

        self._wae_arr = wae_arr  # For WAE exit checks in _check_exit
        ema_arr = calc_ema(c15, self.ema_period).values

        # ATR — use precomputed if available, else compute fresh
        if "atr" in df_15m.columns:
            atr_arr = df_15m["atr"].values
        else:
            atr_arr = calc_atr(h15, l15, c15).values

        # OHLCV arrays
        open_arr = df_15m["open"].values
        close_arr = df_15m["close"].values
        high_arr = df_15m["high"].values
        low_arr = df_15m["low"].values
        ts_arr = df_15m.index
        n_bars = len(df_15m)

        # Start after warmup. Keep 60-bar minimum to preserve historical behavior.
        valid_mask = (
            ~np.isnan(atr_arr)
            & ~np.isnan(t3_arr)
            & ~np.isnan(ema_arr)
            & ~np.isnan(wae_arr)
            & ~np.isnan(exp_arr)
        )
        if valid_mask.any():
            first_valid_idx = int(np.argmax(valid_mask))
            start_idx = max(60, first_valid_idx + 1)
        else:
            start_idx = max(60, self.ema_period + 10)

        # Pre-compute signals for rule-based strategy mode
        self._precomputed_signals = None
        if self._strategy_rules is not None:
            from ml.feature_engine import generate_features
            from ml.rule_signal import generate_rule_signal

            features = generate_features(df_15m)
            features = features.ffill().fillna(0)

            # Pre-compute all signals into a dict for fast lookup
            precomp = {}
            long_rules = self._strategy_rules["long_rules"]
            short_rules = self._strategy_rules["short_rules"]
            min_match = self._strategy_rules.get("min_rules_match", 3)

            for j in range(start_idx, n_bars):
                feat_dict = features.iloc[j].to_dict()
                sig = generate_rule_signal(
                    feat_dict,
                    long_rules,
                    short_rules,
                    min_rules_match=min_match,
                    param_overrides=self._rule_param_overrides,
                )
                if sig is not None:
                    precomp[ts_arr[j]] = sig

            self._precomputed_signals = precomp

        for i in range(start_idx, n_bars):
            ts = ts_arr[i]

            bar = {
                "open": open_arr[i],
                "high": high_arr[i],
                "low": low_arr[i],
                "close": close_arr[i],
            }

            self.equity_curve.append({"timestamp": ts, "equity": self.capital})

            # Check exit for open position
            if self.position is not None:
                self._apply_funding_cost(ts)
                self._check_exit(bar, ts, i)

            # Check pending entry
            if self.position is None and self.pending_entry is not None:
                if i >= self.pending_entry["entry_idx"]:
                    self._open_position(
                        self.pending_entry["side"],
                        open_arr[i],
                        self.pending_entry["atr"],
                        ts,
                    )
                    self.pending_entry = None
                    if self.position is not None:
                        self._apply_funding_cost(ts)
                        self._check_exit(bar, ts, i)

            if self.position is not None or self.pending_entry is not None:
                continue

            # === SIGNAL GENERATION (closed candle, no look-ahead) ===
            idx = i - 1
            if idx < (start_idx - 1):
                continue

            atr = atr_arr[idx]
            if np.isnan(atr):
                continue

            # === RULE-BASED SIGNALS (ML-discovered strategy) ===
            if self._strategy_rules is not None:
                prev_ts = ts_arr[idx]
                if (
                    hasattr(self, "_precomputed_signals")
                    and self._precomputed_signals is not None
                ):
                    signal_side = self._precomputed_signals.get(prev_ts)
                else:
                    signal_side = None

            # External signals mode (legacy ML-generated)
            elif self._external_signals is not None:
                prev_ts = ts_arr[idx]
                signal_side = self._external_signals.get(prev_ts)
            else:
                close = close_arr[idx]
                t3 = t3_arr[idx]
                ema = ema_arr[idx]
                wae = wae_arr[idx]
                exp = exp_arr[idx]

                if np.isnan(t3) or np.isnan(ema):
                    continue

                wae_exploding = abs(wae) > (exp * self.wae_strength_mult)

                # Loss streak protection
                loss_streak_ok = True
                if (
                    self.loss_streak_trades > 0
                    and len(self.trades) >= self.loss_streak_trades
                ):
                    recent_trades = self.trades[-self.loss_streak_trades :]
                    recent_pnl_pct = sum(
                        t.get("pnl_pct_leveraged", t.get("pnl_pct", 0))
                        for t in recent_trades
                    )
                    if recent_pnl_pct < self.loss_streak_pnl_pct:
                        last_exit = pd.to_datetime(self.trades[-1].get("exit_time", ts))
                        if (ts - last_exit) / pd.Timedelta(minutes=15) < 50:
                            loss_streak_ok = False

                if not loss_streak_ok:
                    continue

                signal_side = generate_signal(
                    close=close,
                    t3=t3,
                    ema=ema,
                    wae=wae,
                    explosion=exp,
                    wae_strength_mult=self.wae_strength_mult,
                )

            if signal_side is None:
                continue

            entry_idx = i + self.entry_latency_bars
            if entry_idx >= n_bars:
                continue

            if entry_idx == i:
                self._open_position(signal_side, open_arr[i], atr, ts)
                if self.position is not None:
                    self._apply_funding_cost(ts)
                    self._check_exit(bar, ts, i)
            else:
                self.pending_entry = {
                    "side": signal_side,
                    "atr": atr,
                    "entry_idx": entry_idx,
                    "signal_time": ts_arr[idx],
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
                pnl = (
                    (exit_price - self.position["entry_price"])
                    * self.position["size"]
                    * self.leverage
                )
            else:
                pnl = (
                    (self.position["entry_price"] - exit_price)
                    * self.position["size"]
                    * self.leverage
                )
            self._close_position(exit_price, pnl, "EOD", final_ts)

        return self._calculate_results()

    def _check_exit(self, bar, ts, bar_idx=0):
        """Exit management with leveraged trigger parity + realistic fills."""
        pos = self.position
        current_pnl_pct = self._position_leveraged_pnl_pct(
            pos["side"], pos["entry_price"], bar["close"]
        )

        if "highest_pnl" not in pos:
            pos["highest_pnl"] = 0.0
            pos["bars_in_trade"] = 0
            pos["highest_price"] = pos["entry_price"]

        pos["highest_pnl"] = max(pos["highest_pnl"], current_pnl_pct)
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

        if (
            self.stale_timeout_bars > 0
            and pos["bars_in_trade"] >= self.stale_timeout_bars
        ):
            if pos["highest_pnl"] < (self.stale_min_profit * 100):
                exit_price = self._fill_price(
                    bar["close"], market_exit_side, pos["atr"], is_limit=False
                )
                if pos["side"] == "LONG":
                    pnl = (
                        (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
                    )
                else:
                    pnl = (
                        (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
                    )
                self._close_position(exit_price, pnl, "STALE", ts)
                return

        if pos["bars_in_trade"] >= self.max_bars:
            exit_price = self._fill_price(
                bar["close"], market_exit_side, pos["atr"], is_limit=False
            )
            if pos["side"] == "LONG":
                pnl = (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
            else:
                pnl = (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
            self._close_position(exit_price, pnl, "MAX_TIME", ts)
            return

        # WAE momentum exit: trend crossed zero against position
        # Only exit if position is at least breakeven — losing trades
        # should be managed by SL, not abandoned by WAE weakness
        if (
            self.wae_exit_enabled
            and self._wae_arr is not None
            and bar_idx >= 1
            and pos["bars_in_trade"] >= 2
            and current_pnl_pct >= 0  # Don't exit losers via WAE
        ):
            wae_cur = float(self._wae_arr[bar_idx])
            wae_prev = float(self._wae_arr[bar_idx - 1])
            if check_wae_exit(pos["side"], wae_cur, wae_prev):
                exit_price = self._fill_price(
                    bar["close"], market_exit_side, pos["atr"], is_limit=False
                )
                if pos["side"] == "LONG":
                    pnl = (
                        (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
                    )
                else:
                    pnl = (
                        (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
                    )
                self._close_position(exit_price, pnl, "WAE_EXIT", ts)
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
                exit_price = self._fill_price(
                    bar["close"], market_exit_side, pos["atr"], is_limit=False
                )
                if pos["side"] == "LONG":
                    pnl = (
                        (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
                    )
                else:
                    pnl = (
                        (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
                    )
                self._close_position(exit_price, pnl, "RETRACE", ts)
                return

        if (
            pos["bars_in_trade"] <= self.early_bars
            and current_pnl_pct < self.early_pnl_threshold
        ):
            exit_price = self._fill_price(
                bar["close"], market_exit_side, pos["atr"], is_limit=False
            )
            if pos["side"] == "LONG":
                pnl = (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
            else:
                pnl = (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
            self._close_position(exit_price, pnl, "EARLY", ts)
            return

        if current_pnl_pct >= self.partial_close_pct and not pos.get(
            "partial_taken", False
        ):
            partial_size = pos["size"] * self.partial_size
            exit_price = self._fill_price(
                bar["close"], market_exit_side, pos["atr"], is_limit=False
            )

            if pos["side"] == "LONG":
                partial_pnl = (
                    (exit_price - pos["entry_price"]) * partial_size * self.leverage
                )
            else:
                partial_pnl = (
                    (pos["entry_price"] - exit_price) * partial_size * self.leverage
                )

            partial_pnl -= self._fee_amount(partial_size, exit_price, is_maker=False)
            capital_before_partial = self.capital
            self.capital += partial_pnl
            pos["size"] -= partial_size
            pos["partial_taken"] = True

            self.trades.append(
                {
                    "entry_time": pos["entry_time"],
                    "exit_time": ts,
                    "side": pos["side"],
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "size": partial_size,
                    "pnl": partial_pnl,
                    "pnl_pct": (partial_pnl / max(capital_before_partial, 1e-9)) * 100,
                    "pnl_pct_leveraged": self._position_leveraged_pnl_pct(
                        pos["side"], pos["entry_price"], exit_price
                    ),
                    "funding_paid": 0.0,
                    "reason": "PARTIAL",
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
                pos["sl"] = max(pos["sl"], bar["close"] - trail_distance)
            else:
                pos["sl"] = min(pos["sl"], bar["close"] + trail_distance)

        if pos["highest_pnl"] >= self.breakeven_trigger:
            if pos["side"] == "LONG":
                pos["sl"] = max(pos["sl"], pos["entry_price"] * 1.001)
            else:
                pos["sl"] = min(pos["sl"], pos["entry_price"] * 0.999)

        sl_reason = (
            "BE"
            if pos["highest_pnl"] >= self.breakeven_trigger
            else ("TS" if pos["highest_pnl"] >= self.trail_start else "SL")
        )

        if pos["side"] == "LONG":
            sl_hit = bar["low"] <= pos["sl"]
            tp_hit = self._tp_reached(pos, bar)
        else:
            sl_hit = bar["high"] >= pos["sl"]
            tp_hit = self._tp_reached(pos, bar)

        if sl_hit and tp_hit:
            first_hit = self._resolve_dual_hit(pos, bar)
            if first_hit == "SL":
                exit_price = self._fill_price(
                    pos["sl"], market_exit_side, pos["atr"], is_limit=False
                )
                if pos["side"] == "LONG":
                    pnl = (
                        (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
                    )
                else:
                    pnl = (
                        (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
                    )
                self._close_position(exit_price, pnl, sl_reason, ts)
            else:
                exit_price = pos["tp"]
                if pos["side"] == "LONG":
                    pnl = (
                        (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
                    )
                else:
                    pnl = (
                        (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
                    )
                self._close_position(exit_price, pnl, "TP", ts, is_maker_exit=True)
            return

        if sl_hit:
            exit_price = self._fill_price(
                pos["sl"], market_exit_side, pos["atr"], is_limit=False
            )
            if pos["side"] == "LONG":
                pnl = (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
            else:
                pnl = (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
            self._close_position(exit_price, pnl, sl_reason, ts)
            return

        if tp_hit:
            exit_price = pos["tp"]
            if pos["side"] == "LONG":
                pnl = (exit_price - pos["entry_price"]) * pos["size"] * self.leverage
            else:
                pnl = (pos["entry_price"] - exit_price) * pos["size"] * self.leverage
            self._close_position(exit_price, pnl, "TP", ts, is_maker_exit=True)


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
def run_comparison(df_15m, presets=None, n_splits=4):
    """Run all presets through walk-forward and compare"""
    if presets is None:
        presets = OPTIMIZATION_PRESETS

    all_results = {}
    total_bars = len(df_15m)
    split_size = total_bars // n_splits

    for name, params in presets.items():
        period_results = []

        for i in range(1, n_splits):
            test_start = i * split_size
            test_end = (i + 1) * split_size if i < n_splits - 1 else total_bars
            test_df = df_15m.iloc[test_start:test_end].copy()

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
    import os
    import sys
    from collections import Counter

    # Check for BTC argument
    symbol = "BTC" if len(sys.argv) > 1 and sys.argv[1].upper() == "BTC" else "SOL"

    # Try multiple data paths
    data_paths = [
        f"data/historical/{symbol}USDT_15m.csv",
        f"C:/Users/ibiş/Desktop/TradeBOTU/data/historical/{symbol}USDT_15m.csv",
    ]

    df_15m = None
    for path in data_paths:
        if os.path.exists(path):
            df_15m = pd.read_csv(path)
            df_15m["timestamp"] = pd.to_datetime(df_15m["timestamp"])
            df_15m.set_index("timestamp", inplace=True)
            print(f"Data loaded: {path}")
            print(
                f"Range: {df_15m.index[0]} -> {df_15m.index[-1]} ({len(df_15m)} bars, {(df_15m.index[-1] - df_15m.index[0]).days} days)"
            )
            break

    if df_15m is None:
        print(f"ERROR: {symbol}USDT_15m.csv not found!")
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
        result = bt.run(df_15m)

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
