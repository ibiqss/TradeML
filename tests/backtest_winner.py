# -*- coding: utf-8 -*-
"""Full 24-month backtest: K-fold winner with 8% risk + compound."""
import sys
sys.path.insert(0, ".")

from ml.indicator_discoverer import IndicatorCombo, _run_backtest

COMBO = IndicatorCombo(
    regime_target="volatile",
    signal_trigger="fvg",
    signal_period=10,
    signal_fast_period=11,
    signal_slow_period=26,
    signal_mult=2.36,
    trailing_activation_atr=3.92,
    trailing_step_atr=0.24,
    hard_stop_loss_atr=3.46,
    tp_atr_mult=3.31,
    max_bars=44,
    cooldown_bars=5,
)

import pandas as pd
df = pd.read_csv("data/historical/SOLUSDT_15m.csv", parse_dates=["timestamp"], index_col="timestamp")
print(f"Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")

# Run both modes side by side
for label, risk, compound in [
    ("SAFE (2% risk, no compound)", 0.02, True),
    ("AGGRESSIVE (8% risk, compound)", 0.08, False),
]:
    result = _run_backtest(
        df, COMBO,
        initial_capital=100.0,
        risk_per_trade=risk,
        fixed_size_mode=compound,  # True=fixed, False=compound
        leverage=10,
    )
    if result is None:
        print(f"\n{label}: FAILED!")
        continue

    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Trades:        {result.get('total_trades', 0)}")
    print(f"  PnL:           {result.get('total_pnl_pct', 0):+.1f}%")
    print(f"  Sharpe:        {result.get('sharpe_ratio', 0):.2f}")
    print(f"  Win Rate:      {result.get('win_rate', 0):.1f}%")
    print(f"  Max DD:        {result.get('max_drawdown', 0):.1f}%")
    print(f"  Profit Factor: {result.get('profit_factor', 0):.2f}")
    print(f"  Final Capital: ${result.get('final_capital', 100):.2f}")