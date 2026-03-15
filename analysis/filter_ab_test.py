# -*- coding: utf-8 -*-
"""A/B filter comparison — shows impact of each filter on performance."""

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


def run_bt(label: str, **overrides) -> None:
    bt = OptimizedBacktest(
        initial_capital=FIXED_PARAMS["initial_capital"],
        risk_per_trade=FIXED_PARAMS["risk_per_trade"],
        leverage=FIXED_PARAMS["leverage"],
        fee_rate=FIXED_PARAMS["fee_rate"],
        sl_atr_mult=float(combo.get("hard_stop_loss_atr", 3.2)),
        tp_atr_mult=float(combo.get("tp_atr_mult", 3.5)),
        trail_start=float(combo.get("trailing_activation_atr", 2.5)),
        max_bars=int(combo.get("max_bars", 30)),
        **overrides,
    )
    bt._external_signals = signals_dict
    r = bt.run(df)
    n = r.get("total_trades", 0)
    wr = r.get("win_rate", 0)
    pnl = r.get("total_pnl_pct", 0)
    dd = r.get("max_drawdown", 0)
    pf = r.get("profit_factor", 0)
    sh = r.get("sharpe_ratio", 0)
    print(
        f"  {label:30s} | {n:5d} | {wr:5.1f}% | {pnl:+9.1f}% | {dd:5.1f}% | {pf:5.2f} | {sh:5.2f}"
    )


FILTER_ON = dict(
    filter_wick_rejection=True,
    filter_wick_min_pct=0.05,
    filter_atr_regime=True,
    filter_atr_min_ratio=0.5,
    filter_atr_max_ratio=2.0,
    filter_rsi_guard=True,
    filter_rsi_ob=80.0,
    filter_rsi_os=30.0,
)

print(
    f"\n  {'Config':30s} | {'Trd':>5s} | {'WR':>5s}  | {'PnL':>9s}  | {'DD':>5s}  | {'PF':>5s} | Sharpe"
)
print("  " + "-" * 90)

# All ON
run_bt("All filters ON", **FILTER_ON)

# All OFF
run_bt("All filters OFF")

# One filter at a time OFF
no_wick = {**FILTER_ON}
no_wick["filter_wick_rejection"] = False
run_bt("Wick OFF only", **no_wick)

no_atr = {**FILTER_ON}
no_atr["filter_atr_regime"] = False
run_bt("ATR regime OFF only", **no_atr)

no_rsi = {**FILTER_ON}
no_rsi["filter_rsi_guard"] = False
run_bt("RSI guard OFF only", **no_rsi)
