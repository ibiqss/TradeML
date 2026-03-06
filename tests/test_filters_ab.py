"""Quick A/B test: filters ON vs OFF."""
import pytest
import pandas as pd
import sys
from pathlib import Path

pytestmark = pytest.mark.integration
import json

sys.path.insert(0, ".")
from analysis.optimized_backtest import OptimizedBacktest
from ml.indicator_signals import compute_combo_signals

# Load strategy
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
df = pd.read_csv("data/historical/SOLUSDT_15m.csv", parse_dates=["timestamp"])
df.set_index("timestamp", inplace=True)
df = df.sort_index()

# Compute signals
signals = compute_combo_signals(df, combo)
signals_dict = {
    ts: sig for ts, sig in signals.items()
    if isinstance(sig, str) and sig in ("LONG", "SHORT")
}
print(f"Total signals: {len(signals_dict)}")

BT_PARAMS = dict(
    initial_capital=10000, leverage=10, sl_atr_mult=1.7, tp_atr_mult=4.1,
    trail_start=2.3, trail_mult_low=0.6, trail_mult_mid=0.6, trail_mult_high=0.6,
    max_bars=18, fixed_size_mode=True,
)

# Run WITH filters (default on)
bt1 = OptimizedBacktest(**BT_PARAMS)
bt1._external_signals = signals_dict
r1 = bt1.run(df)

# Run WITHOUT filters
bt2 = OptimizedBacktest(
    **BT_PARAMS,
    filter_volume_confirm=False, filter_wick_rejection=False,
    filter_body_quality=False, filter_atr_regime=False,
    filter_rsi_guard=False, exit_vol_dryup=False, exit_mom_fade=False,
)
bt2._external_signals = signals_dict
r2 = bt2.run(df)

print("\n=== WITH FILTERS ===")
print(f"Trades: {r1['total_trades']}, WR: {r1['win_rate']:.1f}%, "
      f"PnL: {r1['total_pnl_pct']:.1f}%, DD: {r1['max_drawdown']:.1f}%, "
      f"PF: {r1['profit_factor']:.2f}, Sharpe: {r1['sharpe_ratio']:.2f}")
print(f"Exits: {r1.get('reason_counts', {})}")

print("\n=== WITHOUT FILTERS (baseline) ===")
print(f"Trades: {r2['total_trades']}, WR: {r2['win_rate']:.1f}%, "
      f"PnL: {r2['total_pnl_pct']:.1f}%, DD: {r2['max_drawdown']:.1f}%, "
      f"PF: {r2['profit_factor']:.2f}, Sharpe: {r2['sharpe_ratio']:.2f}")
print(f"Exits: {r2.get('reason_counts', {})}")

print(f"\nFilters eliminated {r2['total_trades'] - r1['total_trades']} entries")
delta_wr = r1["win_rate"] - r2["win_rate"]
delta_pf = r1["profit_factor"] - r2["profit_factor"]
print(f"WR change: {delta_wr:+.1f}%  |  PF change: {delta_pf:+.2f}")
