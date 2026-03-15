# -*- coding: utf-8 -*-
"""Quick backtest for recent N days — signal + trade diagnostics.

Usage:
    python analysis/quick_backtest.py          # last 5 days
    python analysis/quick_backtest.py --days 7 # last 7 days
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.optimized_backtest import OptimizedBacktest
from analysis.scoring import FIXED_PARAMS
from ml.indicator_signals import compute_combo_signals
from strategy.active_strategy import active_pointer_path, load_strategy_payload
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--strategy", default=str(active_pointer_path(ROOT)))
    args = parser.parse_args()

    payload, _, _ = load_strategy_payload(Path(args.strategy), ROOT)
    combo = payload["combo"]
    csv_path = ROOT / "data" / "historical" / "SOLUSDT_15m.csv"
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    cutoff = df.index[-1] - pd.Timedelta(days=args.days)

    print(f"Data: {df.index[0]} → {df.index[-1]} ({len(df)} bars)")
    print(f"Window: last {args.days} days from {cutoff}\n")

    # ── Signals ──
    signals = compute_combo_signals(df, combo)
    recent = signals.loc[cutoff:]
    n_long = int((recent == "LONG").sum())
    n_short = int((recent == "SHORT").sum())
    print(f"Signals (last {args.days}d): {n_long} LONG, {n_short} SHORT")
    for idx, val in recent.dropna().items():
        print(f"  {idx.strftime('%m/%d %H:%M')} → {val}")

    # ── Backtest ──
    valid = signals.dropna()
    signals_dict = {ts: str(sig) for ts, sig in valid.items()}
    print(f"\nTotal signal entries (full data): {len(signals_dict)}")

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
    result = bt.run(df)

    if result is None:
        print("\n❌ Backtest returned None")
        return

    if not isinstance(result, dict):
        print(f"\nUnexpected result type: {type(result)}")
        return

    trades = result.get("trades", [])

    # Filter last N days
    recent_trades = []
    for t in trades:
        entry = t.get("entry_time", "") if isinstance(t, dict) else ""
        if entry and pd.Timestamp(entry) >= cutoff:
            recent_trades.append(t)

    print(f"\n{'=' * 50}")
    print(f"Total trades: {len(trades)} | Last {args.days}d: {len(recent_trades)}")

    if recent_trades:
        wins = sum(1 for t in recent_trades if t.get("pnl_pct", 0) > 0)
        total_pnl = sum(t.get("pnl_pct", 0) for t in recent_trades)
        print(
            f"Win rate: {wins}/{len(recent_trades)} ({100 * wins / len(recent_trades):.0f}%)"
        )
        print(f"Total PnL: {total_pnl:+.2f}%\n")
        for t in recent_trades:
            pnl = t.get("pnl_pct", 0)
            icon = "✅" if pnl > 0 else "❌"
            print(
                f"  {icon} {t.get('entry_time', '')} {t.get('side', '')} "
                f"→ {t.get('exit_reason', '')} PnL: {pnl:+.2f}%"
            )
    else:
        print("  No trades in this window")

    # Summary stats
    print(f"\n{'=' * 50}")
    print(f"  Win Rate: {result.get('win_rate', 'N/A')}")
    print(f"  Sharpe: {result.get('sharpe_ratio', 'N/A')}")
    print(f"  Profit Factor: {result.get('profit_factor', 'N/A')}")
    print(f"  Max DD: {result.get('max_drawdown', 'N/A')}")
    print(f"  Total PnL: {result.get('total_pnl_pct', 'N/A')}%")


if __name__ == "__main__":
    main()
