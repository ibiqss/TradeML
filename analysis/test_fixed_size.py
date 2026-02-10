"""Fixed-size backtest: GENETIC_V2 parametreleri, compound growth kapalı"""
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimized_backtest import OptimizedBacktest

df = pd.read_csv('data/historical/SOLUSDT_15m.csv', parse_dates=['timestamp'], index_col='timestamp')

bt = OptimizedBacktest(
    fixed_size_mode=True,
    adx_threshold_long=11,
    adx_threshold_short=37.70,
    sl_atr_mult=2.17,
    tp_atr_mult=1.0,
    wae_strength_mult=0.5,
    volume_mult_long=1.70,
    volume_mult_short=0.57,
    partial_close_pct=1.30,
    max_bars=21,
    rsi_long_max=97.47,
    rsi_short_min=0.94,
    rsi_short_max=60.29,
    enable_longs=True,
    min_consecutive_green=3,
    atr_spike_max=3.0,
    atr_ratio_max_long=3.0,
    adx_slope_max_short=10.0,
    risk_per_trade=0.21,
    stale_timeout_bars=2,
    stale_min_profit=0.0034,
    partial_size=1.0,
    breakeven_trigger=2.93,
    early_bars=4,
    early_pnl_threshold=-5.0
)

r = bt.run(df)
trades = r['trades']

print("=" * 70)
print("FIXED SIZE BACKTEST (compound growth YOK)")
print("=" * 70)
print(f"  PnL:            +{r['total_pnl_pct']:.1f}%")
print(f"  Win Rate:       {r['win_rate']:.1f}%")
print(f"  Max Drawdown:   {r['max_drawdown']:.1f}%")
print(f"  Sharpe Ratio:   {r['sharpe_ratio']:.2f}")
print(f"  Profit Factor:  {r['profit_factor']:.2f}")
print(f"  Trades:         {r['total_trades']}")
print(f"  Final Capital:  ${r['final_capital']:.2f}")
print(f"  Avg Win:        ${r['avg_win']:.2f}")
print(f"  Avg Loss:       ${r['avg_loss']:.2f}")

if r['avg_loss'] != 0:
    print(f"  Risk/Reward:    {abs(r['avg_win'] / r['avg_loss']):.2f}")

# Exit reason breakdown
print(f"\nExit Reasons:")
reasons = trades['reason'].value_counts()
for reason, count in reasons.items():
    reason_trades = trades[trades['reason'] == reason]
    reason_pnl = reason_trades['pnl'].sum()
    print(f"  {reason:>10}: {count:>3} trades | PnL: ${reason_pnl:>+8.2f}")

# Her trade detay
print(f"\n{'='*70}")
print("TÜM TRADE'LER (tekil)")
print(f"{'='*70}")
print(f"{'#':>3} {'Side':>5} {'Entry':>10} {'Exit':>10} {'PnL$':>10} {'PnL%':>8} {'Reason':>8} {'Bars':>5}")
print("-" * 70)

for idx, t in trades.iterrows():
    pnl_pct = t.get('pnl_pct', (t['pnl'] / 100) * 100)
    bars = ""
    marker = "✅" if t['pnl'] > 0 else "❌"
    print(f"{idx:>3} {t['side']:>5} {t['entry_price']:>10.4f} {t['exit_price']:>10.4f} "
          f"${t['pnl']:>+9.2f} {pnl_pct:>+7.2f}% {t['reason']:>8} {marker}")
