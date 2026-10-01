# -*- coding: utf-8 -*-
"""Canonical motif backtest for mechanism-first 1h research.

This engine is intentionally simpler than ``OptimizedBacktest``. It exists for
forced-flow/event-zone motifs where the research contract is:

- signal is observed on a closed 1h candle N,
- entry is no earlier than N+1 open,
- exits are fixed-time or simple hard SL/TP,
- no trailing stop, no partial close, no optimizer behavior.

Research-only. This module does not create live configs, approved strategies, or
strategy candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis.pipeline_contracts import ExecutionProfile


@dataclass(frozen=True)
class MotifBacktestConfig:
    initial_capital: float = 10_000.0
    position_fraction: float = 1.0
    max_bars: int = 16
    fee_bps_per_side: float = 5.0
    slippage_bps_per_side: float = 5.0
    stop_atr_mult: float | None = None
    take_profit_atr_mult: float | None = None
    atr_col: str = "atr14"
    dual_hit_policy: str = "conservative"
    allow_compounding: bool = False
    execution_profile_id: str = "closed_candle_next_open_fixed_horizon_v1"
    stress_bps: float = 0.0
    entry_latency_bars: int = 0

    def execution_profile(self, timeframe: str = "1h") -> ExecutionProfile:
        return ExecutionProfile(
            profile_id=self.execution_profile_id,
            timeframe=timeframe,
            horizon_bars=self.max_bars,
            fee_bps_per_side=self.fee_bps_per_side,
            slippage_bps_per_side=self.slippage_bps_per_side,
            stress_bps=self.stress_bps,
            sizing_mode="position_fraction",
            entry_latency_bars=self.entry_latency_bars,
        )


def _ensure_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out.sort_index()


def _signal_side(value: Any, default_side: str | None = None) -> str | None:
    if isinstance(value, str):
        upper = value.upper()
        return upper if upper in {"LONG", "SHORT"} else None
    if bool(value) and default_side is not None:
        return default_side.upper()
    return None


def _fill_price(price: float, side: str, *, is_entry: bool, slippage_bps: float) -> float:
    direction = 1.0 if side == "LONG" else -1.0
    # Entry adverse: long pays up, short sells down. Exit adverse is opposite.
    sign = direction if is_entry else -direction
    return float(price) * (1.0 + sign * slippage_bps / 10000.0)


def _profit_factor(pnl: pd.Series) -> float | None:
    wins = pnl[pnl > 0].sum()
    losses = pnl[pnl < 0].abs().sum()
    if losses <= 0:
        return None
    return float(wins / losses)


def summarize_motif_trades(trades: pd.DataFrame, initial_capital: float = 10_000.0) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "avg_mfe_bps": None,
            "avg_mae_bps": None,
            "mfe_mae_ratio": None,
            "exit_reasons": {},
        }
    pnl = trades["pnl"].astype(float)
    equity = initial_capital + pnl.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax().replace(0.0, np.nan)
    avg_mfe = float(trades["mfe_bps"].mean()) if "mfe_bps" in trades else None
    avg_mae = float(trades["mae_bps"].mean()) if "mae_bps" in trades else None
    return {
        "trades": int(len(trades)),
        "total_pnl": float(pnl.sum()),
        "total_pnl_pct": float(pnl.sum() / initial_capital * 100.0),
        "profit_factor": _profit_factor(pnl),
        "win_rate": float((pnl > 0).mean()),
        "max_drawdown_pct": float(dd.max() * 100.0) if dd.notna().any() else 0.0,
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None,
        "exit_reasons": trades["exit_reason"].value_counts().to_dict(),
    }


def run_motif_backtest(
    frame: pd.DataFrame,
    signals: pd.Series,
    *,
    default_side: str | None = None,
    config: MotifBacktestConfig | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run a simple non-overlapping motif backtest.

    ``signals`` may contain ``"LONG"``/``"SHORT"`` values, or booleans when
    ``default_side`` is provided. A signal timestamp is the decision candle; the
    entry fill uses the next candle open.
    """

    cfg = config or MotifBacktestConfig()
    df = _ensure_index(frame)
    sig = signals.reindex(df.index)
    if cfg.max_bars < 1:
        raise ValueError("max_bars must be >= 1")
    if cfg.entry_latency_bars < 0:
        raise ValueError("entry_latency_bars must be >= 0")
    profile = cfg.execution_profile(timeframe="1h")

    capital = float(cfg.initial_capital)
    rows: list[dict[str, Any]] = []
    i = 0
    # A signal at i enters at i+1 and must have exactly max_bars complete
    # candles available, including the entry candle.
    while i < len(df) - cfg.max_bars - cfg.entry_latency_bars:
        side = _signal_side(sig.iloc[i], default_side)
        if side is None:
            i += 1
            continue

        entry_i = profile.expected_entry_index(i)
        exit_deadline = profile.expected_exit_index(i)
        signal_ts = df.index[i]
        entry_ts = df.index[entry_i]
        entry_raw = float(df["open"].iloc[entry_i])
        entry = _fill_price(entry_raw, side, is_entry=True, slippage_bps=cfg.slippage_bps_per_side)
        atr = float(df[cfg.atr_col].iloc[i]) if cfg.atr_col in df.columns and pd.notna(df[cfg.atr_col].iloc[i]) else np.nan
        stop = None
        tp = None
        if np.isfinite(atr) and atr > 0:
            if cfg.stop_atr_mult is not None:
                stop = entry - cfg.stop_atr_mult * atr if side == "LONG" else entry + cfg.stop_atr_mult * atr
            if cfg.take_profit_atr_mult is not None:
                tp = entry + cfg.take_profit_atr_mult * atr if side == "LONG" else entry - cfg.take_profit_atr_mult * atr

        notional_base = capital if cfg.allow_compounding else cfg.initial_capital
        notional = max(0.0, notional_base * cfg.position_fraction)
        exit_i = exit_deadline
        exit_reason = "MAX_TIME"
        exit_raw = float(df["close"].iloc[exit_deadline])

        path = df.iloc[entry_i : exit_deadline + 1]

        def _stop_fill_price(bar: pd.Series) -> float:
            """Model a stop-market gap at the first executable price.

            If the candle opens through the stop, the order cannot be filled
            at the stale stop trigger; it executes at the adverse open.
            """
            if stop is None:
                return float(bar["close"])
            bar_open = float(bar["open"])
            if side == "LONG" and bar_open <= float(stop):
                return bar_open
            if side == "SHORT" and bar_open >= float(stop):
                return bar_open
            return float(stop)

        for j, (_, bar) in enumerate(path.iterrows(), start=entry_i):
            hit_stop = False
            hit_tp = False
            if stop is not None:
                hit_stop = bool(bar["low"] <= stop) if side == "LONG" else bool(bar["high"] >= stop)
            if tp is not None:
                hit_tp = bool(bar["high"] >= tp) if side == "LONG" else bool(bar["low"] <= tp)
            if hit_stop and hit_tp:
                exit_i = j
                if cfg.dual_hit_policy == "optimistic":
                    exit_reason = "TP"
                    exit_raw = float(tp)
                else:
                    exit_reason = "SL"
                    exit_raw = _stop_fill_price(bar)
                break
            if hit_stop:
                exit_i = j
                exit_reason = "SL"
                exit_raw = _stop_fill_price(bar)
                break
            if hit_tp:
                exit_i = j
                exit_reason = "TP"
                exit_raw = float(tp)
                break

        # Slippage is adverse to the open position on both fills: a long exits
        # lower and a short exits higher. `_fill_price` therefore receives the
        # original position side for entry and exit.
        exit_price = _fill_price(exit_raw, side, is_entry=False, slippage_bps=cfg.slippage_bps_per_side)
        direction = 1.0 if side == "LONG" else -1.0
        gross_ret = (exit_price - entry) / entry * direction
        fee_cost = (cfg.fee_bps_per_side * 2.0) / 10000.0
        stress_cost = float(cfg.stress_bps) / 10000.0
        pnl = notional * (gross_ret - fee_cost - stress_cost)
        capital += pnl

        trade_path = df.iloc[entry_i : exit_i + 1]
        if side == "LONG":
            mfe = (float(trade_path["high"].max()) - entry) / entry * 10000.0
            mae = (entry - float(trade_path["low"].min())) / entry * 10000.0
        else:
            mfe = (entry - float(trade_path["low"].min())) / entry * 10000.0
            mae = (float(trade_path["high"].max()) - entry) / entry * 10000.0

        rows.append(
            {
                "signal_time": signal_ts,
                "entry_time": entry_ts,
                "exit_time": df.index[exit_i],
                "side": side,
                "entry_price": entry,
                "exit_price": exit_price,
                "entry_latency_bars": int(cfg.entry_latency_bars),
                "notional": notional,
                "pnl": float(pnl),
                "pnl_pct_initial": float(pnl / cfg.initial_capital * 100.0),
                "gross_return_bps": float(gross_ret * 10000.0),
                "net_return_bps": float((gross_ret - fee_cost - stress_cost) * 10000.0),
                "mfe_bps": float(max(0.0, mfe)),
                "mae_bps": float(max(0.0, mae)),
                "holding_bars": int(exit_i - entry_i + 1),
                "exit_reason": exit_reason,
                "capital_after": float(capital),
                "fee_bps_per_side": float(cfg.fee_bps_per_side),
                "slippage_bps_per_side": float(cfg.slippage_bps_per_side),
                "stress_bps": float(cfg.stress_bps),
                "execution_profile_id": cfg.execution_profile_id,
                "entry_latency_bars": cfg.entry_latency_bars,
                "scenario": "stress" if float(cfg.stress_bps) > 0 else "base",
                "engine": "motif_canonical",
            }
        )
        # Non-overlap and no same-bar re-entry after close.
        i = exit_i + 1

    trades = pd.DataFrame(rows)
    summary = summarize_motif_trades(trades, initial_capital=cfg.initial_capital)
    summary.update(
        {
            "research_only": True,
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "final_capital": float(capital),
            "config": {
                "initial_capital": cfg.initial_capital,
                "position_fraction": cfg.position_fraction,
                "max_bars": cfg.max_bars,
                "fee_bps_per_side": cfg.fee_bps_per_side,
                "slippage_bps_per_side": cfg.slippage_bps_per_side,
                "stress_bps": cfg.stress_bps,
                "execution_profile_id": cfg.execution_profile_id,
                "entry_latency_bars": cfg.entry_latency_bars,
                "stop_atr_mult": cfg.stop_atr_mult,
                "take_profit_atr_mult": cfg.take_profit_atr_mult,
                "allow_compounding": cfg.allow_compounding,
            },
        }
    )
    return summary, trades
