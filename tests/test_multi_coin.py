"""Multi-coin backtest - SOL vs BTC vs ETH with the same optimized strategy."""
import pytest
import json
import sys
from pathlib import Path

pytestmark = pytest.mark.integration
sys.path.insert(0, ".")

import pandas as pd
from analysis.optimized_backtest import OptimizedBacktest
from ml.indicator_signals import compute_combo_signals


def run_bt(df, combo, label):
    signals = compute_combo_signals(df, combo)
    signals_dict = {
        ts: sig for ts, sig in signals.items()
        if isinstance(sig, str) and sig in ("LONG", "SHORT")
    }
    bt = OptimizedBacktest(
        initial_capital=10_000, leverage=10,
        sl_atr_mult=float(combo.get("hard_stop_loss_atr", 2.0)),
        tp_atr_mult=float(combo.get("tp_atr_mult", 4.0)),
        trail_start=float(combo.get("trailing_activation_atr", 2.0)),
        trail_mult_low=float(combo.get("trailing_step_atr", 0.5)),
        trail_mult_mid=float(combo.get("trailing_step_atr", 0.5)),
        trail_mult_high=float(combo.get("trailing_step_atr", 0.5)),
        max_bars=int(combo.get("max_bars", 20)),
        fixed_size_mode=True,
        fee_rate=0.001, slippage=0.0005, slippage_model="fixed",
        dual_hit_policy="conservative", spread_bps=1.5, funding_rate_per_8h=0.0001,
        stale_timeout_bars=int(combo.get("stale_timeout_bars", 0)),
        stale_min_profit=float(combo.get("stale_min_profit", 0.003)),
        partial_close_pct=float(combo.get("partial_close_pct", 999)),
        partial_size=float(combo.get("partial_size", 0)),
        retrace_trigger=float(combo.get("retrace_trigger", 999)),
        retrace_exit_pct=float(combo.get("retrace_exit_pct", 999)),
        loss_streak_trades=5, loss_streak_pnl_pct=-22,
        filter_rsi_guard=bool(combo.get("filter_rsi_guard", False)),
        filter_rsi_ob=float(combo.get("filter_rsi_ob", 75.0)),
        filter_rsi_os=float(combo.get("filter_rsi_os", 25.0)),
        exit_vol_dryup=bool(combo.get("exit_vol_dryup", False)),
        exit_vol_dryup_ratio=float(combo.get("exit_vol_dryup_ratio", 0.4)),
        exit_vol_dryup_lookback=int(combo.get("exit_vol_dryup_lookback", 5)),
        exit_mom_fade=bool(combo.get("exit_mom_fade", False)),
        exit_mom_fade_threshold=float(combo.get("exit_mom_fade_threshold", 0.002)),
        exit_mom_fade_min_bars=int(combo.get("exit_mom_fade_min_bars", 10)),
    )
    bt._external_signals = signals_dict
    return bt.run(df)


ptr_path = Path("strategies/active/active.json")
if ptr_path.exists():
    ptr = json.load(open(ptr_path, encoding="utf-8"))
    target = ptr.get("active_strategy")
    if target:
        combo = json.load(open(target, encoding="utf-8"))["combo"]
    else:
        combo = json.load(open("strategies/active.json", encoding="utf-8"))["combo"]
else:
    combo = json.load(open("strategies/active.json", encoding="utf-8"))["combo"]

coins = {
    "SOL": "data/historical/SOLUSDT_15m.csv",
    "BTC": "data/historical/BTCUSDT_15m.csv",
    "ETH": "data/historical/ETHUSDT_15m.csv",
}

print("=" * 80)
print(f"{'MULTI-COIN BACKTEST - SOL-optimized strategy on all coins':^80}")
print("=" * 80)
print(f"{'Coin':>6} | {'Trades':>7} | {'WR':>6} | {'PnL':>10} | {'Sharpe':>7} | {'DD':>6} | {'PF':>6} | {'$10K →':>12}")
print("-" * 80)

for coin, path in coins.items():
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    r = run_bt(df, combo, coin)
    if r:
        print(
            f"{coin:>6} | {r['total_trades']:>7} | {r['win_rate']:>5.1f}% | "
            f"{r['total_pnl_pct']:>+9.1f}% | {r['sharpe_ratio']:>7.2f} | "
            f"{r['max_drawdown']:>5.1f}% | {r['profit_factor']:>5.2f} | "
            f"${r['final_capital']:>10,.0f}"
        )
    else:
        print(f"{coin:>6} | ERROR - backtest returned None")

print("=" * 80)
