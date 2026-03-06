"""Compound backtest + walk-forward analysis for active strategy."""
import pytest
import json
import sys
from pathlib import Path

pytestmark = pytest.mark.integration
sys.path.insert(0, ".")

import pandas as pd
from analysis.optimized_backtest import OptimizedBacktest
from ml.walk_forward_validator import validate_walk_forward
from ml.indicator_signals import compute_combo_signals


def run_backtest(df, combo, fixed_size=True):
    """Run single backtest with all combo params."""
    signals = compute_combo_signals(df, combo)
    signals_dict = {
        ts: sig for ts, sig in signals.items()
        if isinstance(sig, str) and sig in ("LONG", "SHORT")
    }
    bt = OptimizedBacktest(
        initial_capital=10_000,
        leverage=10,
        sl_atr_mult=float(combo.get("hard_stop_loss_atr", 2.0)),
        tp_atr_mult=float(combo.get("tp_atr_mult", 4.0)),
        trail_start=float(combo.get("trailing_activation_atr", 2.0)),
        trail_mult_low=float(combo.get("trailing_step_atr", 0.5)),
        trail_mult_mid=float(combo.get("trailing_step_atr", 0.5)),
        trail_mult_high=float(combo.get("trailing_step_atr", 0.5)),
        max_bars=int(combo.get("max_bars", 20)),
        fixed_size_mode=fixed_size,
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


# Load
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
print(f"Data: {len(df)} bars ({df.index[0].date()} to {df.index[-1].date()})")

# 1) FIXED SIZE
print("\n" + "="*60)
print("1) FIXED SIZE (no compounding)")
print("="*60)
r1 = run_backtest(df, combo, fixed_size=True)
print(f"  Trades: {r1['total_trades']} | WR: {r1['win_rate']:.1f}%")
print(f"  PnL: {r1['total_pnl_pct']:.1f}% | Sharpe: {r1['sharpe_ratio']:.2f}")
print(f"  DD: {r1['max_drawdown']:.1f}% | PF: {r1['profit_factor']:.2f}")
print(f"  $10K -> ${r1['final_capital']:.0f}")
print(f"  Exits: {r1.get('reason_counts', {})}")

# 2) COMPOUND
print("\n" + "="*60)
print("2) COMPOUND MODE (reinvest)")
print("="*60)
r2 = run_backtest(df, combo, fixed_size=False)
print(f"  Trades: {r2['total_trades']} | WR: {r2['win_rate']:.1f}%")
print(f"  PnL: {r2['total_pnl_pct']:.1f}% | Sharpe: {r2['sharpe_ratio']:.2f}")
print(f"  DD: {r2['max_drawdown']:.1f}% | PF: {r2['profit_factor']:.2f}")
print(f"  $10K -> ${r2['final_capital']:.0f}")
print(f"  Exits: {r2.get('reason_counts', {})}")

# 3) WALK-FORWARD
print("\n" + "="*60)
print("3) WALK-FORWARD VALIDATION (6 windows)")
print("="*60)
wf = validate_walk_forward(combo, df, n_windows=6)
print(f"  Avg Train Score: {wf.avg_train_score:.4f}")
print(f"  Avg Test Score:  {wf.avg_test_score:.4f}")
print(f"  Robustness:      {wf.robustness_ratio:.2f} (>0.40 = PASS)")
print(f"  Avg Test PnL:    {wf.avg_test_pnl:.1f}%")
print(f"  Avg Test Sharpe: {wf.avg_test_sharpe:.2f}")
print(f"  Stress Score:    {wf.stress_test_score:.4f}")
print(f"  PROMOTED:        {'YES' if wf.promoted else 'NO'}")
print("\n  Window Details:")
for w in wf.windows:
    train_s = w.train_score if hasattr(w, 'train_score') else w.get('train_score', 0)
    test_s = w.test_score if hasattr(w, 'test_score') else w.get('test_score', 0)
    test_p = w.test_pnl if hasattr(w, 'test_pnl') else w.get('test_pnl', 0)
    test_t = w.test_trades if hasattr(w, 'test_trades') else w.get('test_trades', 0)
    wid = w.window_id if hasattr(w, 'window_id') else w.get('window_id', '?')
    print(f"    W{wid} | Train: {train_s:.3f} | Test: {test_s:.3f} ({test_t}t) | Test PnL: {test_p:.1f}%")
