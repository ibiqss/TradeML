# -*- coding: utf-8 -*-
"""Fast sanity check: signals + backtest on last 5000 SOL bars (no regime)."""
import sys, time
sys.path.insert(0, ".")

import pandas as pd
import random
from ml.indicator_signals import compute_combo_signals
from ml.indicator_discoverer import IndicatorCombo, _run_backtest

# Load last 5000 bars only
df_full = pd.read_csv("data/historical/SOLUSDT_15m.csv", parse_dates=["timestamp"], index_col="timestamp")
df = df_full.tail(5000).copy()
print(f"SOL Data: {len(df)} rows, {df.index[0]} to {df.index[-1]}")

# ===== TEST 1: Signal counts =====
print("\n===== SIGNAL COUNTS (5000 bars) =====")
triggers = [
    "supertrend", "hull_cross", "keltner_breakout", "cvd_divergence",
    "fvg", "msb", "liquidity_sweep", "squeeze_momentum",
    "heikin_ashi", "choppiness", "stoch_rsi", "obv_divergence",
    "rsi_div", "bollinger_reversion", "vwap_dev", "ema_ribbon",
]

for trig in triggers:
    combo = {"signal_trigger": trig, "regime_target": "any",
             "signal_period": 14, "signal_mult": 2.0,
             "signal_fast_period": 9, "signal_slow_period": 21,
             "cooldown_bars": 3}
    t0 = time.time()
    sig = compute_combo_signals(df, combo)
    elapsed = time.time() - t0
    longs = int(sig.eq("LONG").sum())
    shorts = int(sig.eq("SHORT").sum())
    status = "OK" if (longs + shorts) > 10 else ("LOW" if (longs + shorts) > 0 else "ZERO")
    print(f"  {trig:22s}  L:{longs:4d} S:{shorts:4d} T:{longs+shorts:4d}  {elapsed:.2f}s  [{status}]")

# ===== TEST 2: Backtest with regime_target=any (fast) =====
print("\n===== 5 RANDOM BACKTESTS (regime=any, fast) =====")
for i in range(5):
    rng = random.Random(i * 7 + 1)
    combo = IndicatorCombo.random(rng)
    # Force regime_target=any for speed
    combo = IndicatorCombo(
        regime_target="any",
        signal_trigger=combo.signal_trigger,
        signal_period=combo.signal_period,
        signal_fast_period=combo.signal_fast_period,
        signal_slow_period=combo.signal_slow_period,
        signal_mult=combo.signal_mult,
        hard_stop_loss_atr=combo.hard_stop_loss_atr,
        tp_atr_mult=combo.tp_atr_mult,
        trailing_activation_atr=combo.trailing_activation_atr,
        trailing_step_atr=combo.trailing_step_atr,
        max_bars=combo.max_bars,
        cooldown_bars=combo.cooldown_bars,
    )
    t0 = time.time()
    result = _run_backtest(df, combo)
    elapsed = time.time() - t0
    if result is None:
        print(f"  [{i+1}] {combo.signal_trigger:20s}  -> None (too few signals) {elapsed:.1f}s")
    else:
        trades = result.get("total_trades", 0)
        pnl = result.get("total_pnl_pct", 0)
        sharpe = result.get("sharpe_ratio", 0)
        dd = result.get("max_drawdown", 0)
        pf = result.get("profit_factor", 0)
        wr = result.get("win_rate", 0)
        print(f"  [{i+1}] {combo.signal_trigger:20s}  trades={trades:3d}  pnl={pnl:+7.1f}%  "
              f"sharpe={sharpe:.2f}  dd={dd:.1f}%  pf={pf:.2f}  wr={wr:.0f}%  {elapsed:.1f}s")

print("\nDone!")
