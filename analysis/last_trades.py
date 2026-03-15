# -*- coding: utf-8 -*-
"""Show last trades from backtest to diagnose why 0 trades in last 5 days."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.optimized_backtest import OptimizedBacktest
from analysis.scoring import FIXED_PARAMS
from ml.indicator_signals import compute_combo_signals
from strategy.active_strategy import active_pointer_path, load_strategy_payload
import pandas as pd

combo, _, _ = load_strategy_payload(active_pointer_path(ROOT), ROOT)
combo = combo["combo"]
df = pd.read_csv(
    ROOT / "data" / "historical" / "SOLUSDT_15m.csv", parse_dates=["timestamp"]
)
df = df.set_index("timestamp").sort_index()
df = df[~df.index.duplicated(keep="last")]

signals = compute_combo_signals(df, combo)
valid = signals.dropna()
signals_dict = {ts: str(sig) for ts, sig in valid.items()}

bt = OptimizedBacktest(
    initial_capital=FIXED_PARAMS["initial_capital"],
    risk_per_trade=FIXED_PARAMS["risk_per_trade"],
    leverage=FIXED_PARAMS["leverage"],
    fee_rate=FIXED_PARAMS["fee_rate"],
    sl_atr_mult=float(combo.get("hard_stop_loss_atr", 3.2)),
    tp_atr_mult=float(combo.get("tp_atr_mult", 3.5)),
    trail_start=float(combo.get("trailing_activation_atr", 2.5)),
    max_bars=int(combo.get("max_bars", 30)),
)
bt._external_signals = signals_dict
r = bt.run(df)

# Figure out trades format
trades_raw = r.get("trades", [])
print(f"trades type: {type(trades_raw).__name__}")

if isinstance(trades_raw, pd.DataFrame):
    trades_df = trades_raw
elif isinstance(trades_raw, list) and trades_raw:
    print(f"item type: {type(trades_raw[0]).__name__}")
    print(f"sample: {trades_raw[-1]}")
    sys.exit(0)
else:
    # It's bt.closed_trades maybe?
    trades_df = (
        pd.DataFrame(bt.closed_trades)
        if hasattr(bt, "closed_trades")
        else pd.DataFrame()
    )

if trades_df.empty:
    print("No trades!")
    sys.exit(0)

print(f"Columns: {trades_df.columns.tolist()}")
print(f"Total trades: {len(trades_df)}")

# Last 15
print("\n=== Last 15 trades ===")
print(trades_df.tail(15).to_string())

# Last 7 days
cutoff = df.index[-1] - pd.Timedelta(days=7)
if "entry_time" in trades_df.columns:
    recent = trades_df[pd.to_datetime(trades_df["entry_time"]) >= cutoff]
    print(f"\n=== Last 7 days ({cutoff}): {len(recent)} trades ===")
    if not recent.empty:
        print(recent.to_string())
