# -*- coding: utf-8 -*-
"""Exit ablation runner for phase-1 backtest calibration.

Usage:
    python analysis/exit_ablation.py --symbol SOL
    python analysis/exit_ablation.py --data data/historical/SOLUSDT_15m.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from optimized_backtest import OptimizedBacktest


def _load_df(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    if "timestamp" not in df.columns:
        raise ValueError("CSV must contain 'timestamp' column")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    return df


def _load_rules(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_signal_source(df: pd.DataFrame, rules: dict | None):
    if not rules:
        return None, None

    strategy_type = str(rules.get("strategy_type", "")).lower()
    if strategy_type == "indicator_combo":
        from ml.indicator_signals import compute_combo_signals

        combo = rules.get("combo", {})
        signals = compute_combo_signals(df, combo)
        signal_dict = {
            ts: sig
            for ts, sig in signals.items()
            if isinstance(sig, str) and sig in {"LONG", "SHORT"}
        }
        return signal_dict, None

    # Fallback: classic long_rules/short_rules
    return None, rules


PROFILES = {
    "hard_only": {
        "max_bars": 21,
        "stale_timeout_bars": 0,
        "early_bars": 0,
        "retrace_trigger": 999,
        "retrace_exit_pct": 999,
        "partial_close_pct": 999,
        "partial_size": 0,
        "breakeven_trigger": 999,
        "trail_start": 999,
    },
    "conservative": {
        "max_bars": 21,
        "stale_timeout_bars": 5,
        "stale_min_profit": 0.003,
        "early_bars": 1,
        "early_pnl_threshold": -6.0,
        "early_mfe_guard": 0.25,
        "retrace_trigger": 3.5,
        "retrace_exit_pct": 4.5,
        "partial_close_pct": 1.8,
        "partial_size": 0.5,
        "breakeven_trigger": 2.8,
        "trail_start": 2.2,
    },
    "aggressive": {
        "max_bars": 18,
        "stale_timeout_bars": 3,
        "stale_min_profit": 0.004,
        "early_bars": 3,
        "early_pnl_threshold": -2.5,
        "early_mfe_guard": 0.15,
        "retrace_trigger": 2.5,
        "retrace_exit_pct": 3.5,
        "partial_close_pct": 1.2,
        "partial_size": 0.5,
        "breakeven_trigger": 2.2,
        "trail_start": 1.8,
    },
}


def run_profile(
    df: pd.DataFrame, profile_name: str, signal_dict=None, strategy_rules=None
):
    cfg = PROFILES[profile_name]
    bt = OptimizedBacktest(
        fixed_size_mode=True,
        risk_per_trade=0.02,
        leverage=10,
        sl_atr_mult=1.71,
        tp_atr_mult=1.0,
        slippage_model="fixed",
        dual_hit_policy="conservative",
        **cfg,
    )
    bt._external_signals = signal_dict
    bt._strategy_rules = strategy_rules
    result = bt.run(df)
    if "error" in result:
        return {
            "profile": profile_name,
            "trades": 0,
            "wr": 0.0,
            "pnl": 0.0,
            "dd": 0.0,
            "pf": 0.0,
            "stale": 0,
            "early": 0,
            "retrace": 0,
            "tp": 0,
            "sl_like": 0,
        }

    reasons = result.get("reason_counts", {})
    return {
        "profile": profile_name,
        "trades": result.get("total_trades", 0),
        "wr": result.get("win_rate", 0.0),
        "pnl": result.get("total_pnl_pct", 0.0),
        "dd": result.get("max_drawdown", 0.0),
        "pf": result.get("profit_factor", 0.0),
        "stale": reasons.get("STALE", 0),
        "early": reasons.get("EARLY", 0),
        "retrace": reasons.get("RETRACE", 0),
        "tp": reasons.get("TP", 0),
        "sl_like": reasons.get("SL", 0) + reasons.get("TS", 0) + reasons.get("BE", 0),
    }


def main():
    parser = argparse.ArgumentParser(description="Exit ablation for backtest realism")
    parser.add_argument("--symbol", default="SOL", help="Asset symbol prefix, e.g. SOL")
    parser.add_argument("--data", default=None, help="Custom OHLCV CSV path")
    parser.add_argument(
        "--rules",
        default="analysis/strategy_rules.json",
        help="Strategy rules JSON path",
    )
    args = parser.parse_args()

    if args.data:
        data_path = Path(args.data)
    else:
        data_path = Path("data/historical") / f"{args.symbol.upper()}USDT_15m.csv"

    rules_path = Path(args.rules)
    df = _load_df(data_path)
    rules = _load_rules(rules_path)
    signal_dict, strategy_rules = _build_signal_source(df, rules)

    rows = [
        run_profile(
            df,
            profile_name=p,
            signal_dict=signal_dict,
            strategy_rules=strategy_rules,
        )
        for p in ["hard_only", "conservative", "aggressive"]
    ]

    print("\nEXIT ABLATION RESULTS")
    print("-" * 108)
    print(
        f"{'Profile':<14} {'Trades':>6} {'WR%':>6} {'PnL%':>9} {'DD%':>6} {'PF':>6} "
        f"{'STALE':>6} {'EARLY':>6} {'RETR':>6} {'TP':>5} {'SL*':>5}"
    )
    print("-" * 108)
    for r in rows:
        print(
            f"{r['profile']:<14} {r['trades']:>6} {r['wr']:>5.1f} {r['pnl']:>+8.1f} "
            f"{r['dd']:>5.1f} {r['pf']:>6.2f} {r['stale']:>6} {r['early']:>6} "
            f"{r['retrace']:>6} {r['tp']:>5} {r['sl_like']:>5}"
        )
    print("-" * 108)
    print("SL* = SL + TS + BE")


if __name__ == "__main__":
    main()
