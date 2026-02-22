# -*- coding: utf-8 -*-
"""Final K-fold winner — comprehensive compound backtest."""
import sys
sys.path.insert(0, ".")

import json
import pandas as pd
import numpy as np
from pathlib import Path
from ml.indicator_discoverer import IndicatorCombo, _run_backtest
from analysis.optimized_backtest import OptimizedBacktest
from ml.indicator_signals import compute_combo_signals

# Load from latest checkpoint
checkpoint_path = Path("analysis/discovery_runs/checkpoints/latest.json")
with open(checkpoint_path) as f:
    checkpoint = json.load(f)

COMBO_DICT = checkpoint["best_ever"]["combo"]
print(f"Combo: {COMBO_DICT['regime_target'].upper()}:{COMBO_DICT['signal_trigger']}")
print(f"Params: {json.dumps(COMBO_DICT, indent=2)}")
df = pd.read_csv("data/historical/SOLUSDT_15m.csv", parse_dates=["timestamp"], index_col="timestamp")
print(f"Data: {len(df)} bars | {df.index[0]} → {df.index[-1]}")

# ============================================================
# 3 SCENARIOS
# ============================================================
scenarios = [
    ("SAFE: 2% risk, fixed",    0.02, True,  100.0),
    ("MODERATE: 5% risk, compound", 0.05, False, 100.0),
    ("LIVE SIM: 5% risk, compound, $45", 0.05, False, 45.0),
]

for label, risk, fixed, capital in scenarios:
    combo = IndicatorCombo(**COMBO_DICT)
    result = _run_backtest(
        df, combo,
        initial_capital=capital,
        risk_per_trade=risk,
        fixed_size_mode=fixed,
        leverage=10,
    )
    if result is None:
        print(f"\n{label}: FAILED!")
        continue

    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Trades:        {result['total_trades']}")
    print(f"  PnL:           {result['total_pnl_pct']:+.1f}%")
    print(f"  Sharpe:        {result['sharpe_ratio']:.2f}")
    print(f"  Win Rate:      {result['win_rate']:.1f}%")
    print(f"  Max DD:        {result['max_drawdown']:.1f}%")
    print(f"  Profit Factor: {result['profit_factor']:.2f}")
    print(f"  Final Capital: ${result['final_capital']:.2f}")

# ============================================================
# DETAILED COMPOUND ANALYSIS ($45, 5% risk)
# ============================================================
print(f"\n{'#'*55}")
print(f"# DETAYLI ANALİZ: $45 başlangıç, %5 risk, compound")
print(f"{'#'*55}")

# Build the backtest manually for trade access
combo = IndicatorCombo(**COMBO_DICT)

# Compute signals with regime
from ml.regime_detector import RegimeDetector
detector = RegimeDetector()
history = detector.detect_history(df, step=4)
regime_series = None
if history:
    regime_series = pd.Series("any", index=df.index, dtype=object)
    for ts, snapshot in history:
        if ts in regime_series.index:
            regime_series.loc[ts] = snapshot.regime
    regime_series = regime_series.replace("any", pd.NA).ffill().fillna("any")

signals = compute_combo_signals(df, COMBO_DICT, regime_series=regime_series)
signals_dict = {
    ts: sig for ts, sig in signals.items()
    if isinstance(sig, str) and sig in ("LONG", "SHORT")
}

bt = OptimizedBacktest(
    initial_capital=45.0,
    risk_per_trade=0.05,
    leverage=10,
    sl_atr_mult=COMBO_DICT["hard_stop_loss_atr"],
    tp_atr_mult=COMBO_DICT["tp_atr_mult"],
    trail_start=COMBO_DICT["trailing_activation_atr"],
    trail_mult_low=COMBO_DICT["trailing_step_atr"],
    trail_mult_mid=COMBO_DICT["trailing_step_atr"],
    trail_mult_high=COMBO_DICT["trailing_step_atr"],
    fee_rate=0.001,
    slippage=0.0005,
    slippage_model="fixed",
    dual_hit_policy="conservative",
    spread_bps=1.5,
    funding_rate_per_8h=0.0001,
    fixed_size_mode=False,  # COMPOUND ON
    max_bars=COMBO_DICT["max_bars"],
)
bt._external_signals = signals_dict
result = bt.run(df)

trades = bt.trades
if not trades:
    print("No trades!")
    sys.exit(1)

# Monthly PnL
print(f"\n  AYLIK GETİRİ")
print(f"  {'-'*45}")
monthly = {}
for t in trades:
    ts = t.get("entry_time") or t.get("exit_time", "")
    if hasattr(ts, "strftime"):
        month = ts.strftime("%Y-%m")
    else:
        month = str(ts)[:7]
    if month:
        monthly[month] = monthly.get(month, 0) + t.get("pnl_pct", 0)

for m in sorted(monthly.keys()):
    bar_len = max(1, int(abs(monthly[m]) / 3))
    bar = "█" * min(bar_len, 40)
    sign = "+" if monthly[m] >= 0 else ""
    emoji = "🟢" if monthly[m] >= 0 else "🔴"
    print(f"  {m}: {sign}{monthly[m]:>7.1f}%  {emoji} {bar}")

# Win/Loss stats
pnls = [t.get("pnl_pct", 0) for t in trades]
wins = [p for p in pnls if p > 0]
losses = [p for p in pnls if p <= 0]

print(f"\n  WIN/LOSS İSTATİSTİK")
print(f"  {'-'*45}")
print(f"  Kazanç: {len(wins)} trade (ort: {np.mean(wins):.2f}%)" if wins else "  Kazanç: 0")
print(f"  Kayıp:  {len(losses)} trade (ort: {np.mean(losses):.2f}%)" if losses else "  Kayıp: 0")

# Streak
max_win_streak = max_loss_streak = current = 0
for p in pnls:
    if p > 0:
        current = max(0, current) + 1
        max_win_streak = max(max_win_streak, current)
    else:
        current = min(0, current) - 1
        max_loss_streak = max(max_loss_streak, abs(current))

print(f"  Max kazanç serisi: {max_win_streak}")
print(f"  Max kayıp serisi:  {max_loss_streak}")

# Exit reasons
reasons = {}
for t in trades:
    r = t.get("exit_reason", "unknown")
    reasons[r] = reasons.get(r, 0) + 1

print(f"\n  ÇIKIŞ SEBEPLERİ")
print(f"  {'-'*45}")
for r, count in sorted(reasons.items(), key=lambda x: -x[1]):
    print(f"  {r:>18}: {count:>4} ({count/len(trades)*100:.0f}%)")

# Capital curve milestones
print(f"\n  SERMAYE EVRİMİ (${45:.0f} başlangıç)")
print(f"  {'-'*45}")
capital_milestones = [100, 250, 500, 1000, 5000, 10000, 50000, 100000]
cap = 45.0
for i, t in enumerate(trades):
    cap += cap * t.get("pnl_pct", 0) / 100
    for m in capital_milestones[:]:
        if cap >= m:
            ts = t.get("exit_time", t.get("entry_time", "?"))
            if hasattr(ts, "strftime"):
                ts = ts.strftime("%Y-%m-%d")
            print(f"  ${m:>7,} → Trade #{i+1} ({ts})")
            capital_milestones.remove(m)

print(f"\n  Final: ${cap:.2f}")
print("\nDone!")