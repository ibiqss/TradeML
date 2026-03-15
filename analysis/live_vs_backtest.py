# -*- coding: utf-8 -*-
"""
Live vs Backtest Comparison — Son 2 günlük detaylı trade karşılaştırması.
=========================================================================
Binance'dan son 2 günü çeker, strategy_active.json ile backtest çalıştırır,
trade listesini entry/exit fiyat ve zamanlarıyla basar.

Usage:
    python analysis/live_vs_backtest.py
    python analysis/live_vs_backtest.py --days 3 --symbol SOL
    python analysis/live_vs_backtest.py --from 2026-02-26 00:00 --to 2026-02-27 23:59
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402
from ml.indicator_signals import compute_combo_signals  # noqa: E402
from strategy.active_strategy import active_pointer_path, load_strategy_payload  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("LiveVsBacktest")

STRATEGY_PATH = active_pointer_path(ROOT)


# ============================================================================
# DATA FETCHER
# ============================================================================


def fetch_recent_ohlcv(
    symbol: str,
    start_dt: datetime,
    end_dt: datetime,
    timeframe: str = "15m",
) -> pd.DataFrame:
    """Fetch recent OHLCV from Binance Futures — no files saved."""
    try:
        import ccxt
    except ImportError:
        raise ImportError("ccxt not installed: pip install ccxt")

    exchange = ccxt.binanceusdm({"options": {"defaultType": "future"}})
    pair = f"{symbol.upper()}/USDT:USDT"
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    since_ms = int(start_dt.timestamp() * 1000)
    until_ms = int(end_dt.timestamp() * 1000)

    all_candles = []
    cursor = since_ms

    while cursor < until_ms:
        try:
            candles = exchange.fetch_ohlcv(
                pair, timeframe=timeframe, since=cursor, limit=1000
            )
        except Exception as e:
            logger.warning(f"Fetch error: {e}, retrying...")
            time.sleep(2)
            continue
        if not candles:
            break
        all_candles.extend(candles)
        cursor = candles[-1][0] + tf_ms
        time.sleep(0.2)
        if cursor >= until_ms:
            break

    df = pd.DataFrame(
        all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df[df.index <= pd.Timestamp(end_dt)]
    logger.info(
        f"Fetched {len(df):,} candles "
        f"({df.index[0].strftime('%Y-%m-%d %H:%M')} → {df.index[-1].strftime('%Y-%m-%d %H:%M')} UTC)"
    )
    return df


# ============================================================================
# BACKTEST RUNNER (returns full trade list)
# ============================================================================


def run_backtest_detailed(df: pd.DataFrame, combo: dict, leverage: int = 10) -> dict:
    """Run backtest and return result with full trade details."""
    signals = compute_combo_signals(df, combo, regime_series=None)
    signals_dict = {
        ts: sig
        for ts, sig in signals.items()
        if isinstance(sig, str) and sig in ("LONG", "SHORT")
    }
    logger.info(
        f"Signals: {len(signals_dict)} total "
        f"({sum(1 for v in signals_dict.values() if v == 'LONG')} LONG, "
        f"{sum(1 for v in signals_dict.values() if v == 'SHORT')} SHORT)"
    )

    bt = OptimizedBacktest(
        initial_capital=10_000,
        risk_per_trade=0.02,
        leverage=leverage,
        sl_atr_mult=float(combo.get("hard_stop_loss_atr", 2.0)),
        tp_atr_mult=float(combo.get("tp_atr_mult", 4.0)),
        trail_start=float(combo.get("trailing_activation_atr", 2.0)),
        trail_mult_low=float(combo.get("trailing_step_atr", 0.5)),
        trail_mult_mid=float(combo.get("trailing_step_atr", 0.5)),
        trail_mult_high=float(combo.get("trailing_step_atr", 0.5)),
        fee_rate=0.001,
        slippage=0.0005,
        slippage_model="fixed",
        dual_hit_policy="conservative",
        spread_bps=1.5,
        funding_rate_per_8h=0.0001,
        fixed_size_mode=True,
        max_bars=int(combo.get("max_bars", 20)),
        stale_timeout_bars=int(combo.get("stale_timeout_bars", 0)),
        stale_min_profit=float(combo.get("stale_min_profit", 0.003)),
        partial_close_pct=float(combo.get("partial_close_pct", 999)),
        partial_size=float(combo.get("partial_size", 0)),
        retrace_trigger=float(combo.get("retrace_trigger", 999)),
        retrace_exit_pct=float(combo.get("retrace_exit_pct", 999)),
        filter_volume_confirm=bool(combo.get("filter_volume_confirm", False)),
        filter_volume_min_ratio=float(combo.get("filter_volume_min_ratio", 0.8)),
        filter_wick_rejection=bool(combo.get("filter_wick_rejection", False)),
        filter_wick_min_pct=float(combo.get("filter_wick_min_pct", 0.15)),
        filter_body_quality=bool(combo.get("filter_body_quality", False)),
        filter_body_min_ratio=float(combo.get("filter_body_min_ratio", 0.15)),
        filter_body_max_ratio=float(combo.get("filter_body_max_ratio", 0.85)),
        filter_atr_regime=bool(combo.get("filter_atr_regime", False)),
        filter_atr_min_ratio=float(combo.get("filter_atr_min_ratio", 0.5)),
        filter_atr_max_ratio=float(combo.get("filter_atr_max_ratio", 2.5)),
        filter_rsi_guard=bool(combo.get("filter_rsi_guard", False)),
        filter_rsi_ob=float(combo.get("filter_rsi_ob", 75.0)),
        filter_rsi_os=float(combo.get("filter_rsi_os", 25.0)),
        exit_vol_dryup=bool(combo.get("exit_vol_dryup", False)),
        exit_vol_dryup_ratio=float(combo.get("exit_vol_dryup_ratio", 0.4)),
        exit_mom_fade=bool(combo.get("exit_mom_fade", False)),
        exit_mom_fade_threshold=float(combo.get("exit_mom_fade_threshold", 0.002)),
        exit_mom_fade_min_bars=int(combo.get("exit_mom_fade_min_bars", 10)),
    )
    bt._external_signals = signals_dict
    result = bt.run(df)
    result["signals_count"] = len(signals_dict)
    return result


# ============================================================================
# PRINT TRADE TABLE
# ============================================================================


def print_trade_table(result: dict, title: str) -> None:
    """Print trade-by-trade details."""
    trades_df = result.get("trades")
    if trades_df is None or (hasattr(trades_df, "__len__") and len(trades_df) == 0):
        print(f"\n{title}: No trades")
        return

    if hasattr(trades_df, "to_dict"):
        trades = trades_df.to_dict("records")
    else:
        trades = trades_df

    # Filter out PARTIAL for summary (they're sub-trades)
    core = [t for t in trades if t.get("reason") != "PARTIAL"]

    print(f"\n{'=' * 105}")
    print(f"  {title}")
    print(f"{'=' * 105}")
    print(
        f"  {'#':<4} {'Entry Time (UTC)':<20} {'Exit Time (UTC)':<20} {'Side':<6} "
        f"{'Entry':>8} {'Exit':>8} {'PnL%':>7} {'Reason':<12}"
    )
    print(f"  {'-' * 101}")

    total_pnl = 0.0
    for i, t in enumerate(core, 1):
        entry_time = pd.Timestamp(t["entry_time"]).strftime("%m-%d %H:%M")
        exit_time = pd.Timestamp(t["exit_time"]).strftime("%m-%d %H:%M")
        side = t["side"]
        entry_px = t["entry_price"]
        exit_px = t["exit_price"]
        pnl_pct = t["pnl_pct"]
        reason = t["reason"]
        total_pnl += pnl_pct
        flag = "🟢" if pnl_pct > 0 else "🔴"
        print(
            f"  {i:<4} {entry_time:<20} {exit_time:<20} {side:<6} "
            f"{entry_px:>8.3f} {exit_px:>8.3f} {pnl_pct:>+6.2f}% {reason:<12} {flag}"
        )

    print(f"  {'-' * 101}")
    print(
        f"  Toplam: {len(core)} trade | Net PnL: {total_pnl:+.2f}% | "
        f"Sharpe: {result.get('sharpe_ratio', 0):.2f} | "
        f"WR: {result.get('win_rate', 0):.1f}% | "
        f"Max DD: {result.get('max_drawdown', 0):.2f}%"
    )
    print(f"{'=' * 105}")


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Live vs Backtest comparison")
    parser.add_argument("--symbol", type=str, default="SOL")
    parser.add_argument("--days", type=int, default=2, help="Last N days (default: 2)")
    parser.add_argument(
        "--from",
        dest="from_dt",
        type=str,
        default=None,
        help="Start datetime: '2026-02-26 00:00'",
    )
    parser.add_argument(
        "--to",
        dest="to_dt",
        type=str,
        default=None,
        help="End datetime: '2026-02-27 23:59'",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=str(STRATEGY_PATH),
        help="Strategy JSON path (default: strategy_active.json)",
    )
    parser.add_argument("--leverage", type=int, default=10)
    args = parser.parse_args()

    # Load strategy
    strategy_path = Path(args.strategy)
    data, resolved_strategy_path, _pointer_path = load_strategy_payload(
        strategy_path, ROOT
    )
    combo = data.get("combo")
    if combo is None:
        raise ValueError(f"No 'combo' in {strategy_path}")
    trigger = combo.get("signal_trigger", "?")
    extra = combo.get("extra_triggers", [])
    label = f"{trigger}+{'+'.join(str(t) for t in extra)}" if extra else trigger
    logger.info(f"Strategy: {label} | Source: {resolved_strategy_path.name}")

    # Time range
    now = datetime.now(timezone.utc)
    if args.from_dt:
        start_dt = datetime.strptime(args.from_dt, "%Y-%m-%d %H:%M").replace(
            tzinfo=timezone.utc
        )
        end_dt = (
            datetime.strptime(args.to_dt, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            if args.to_dt
            else now
        )
    else:
        end_dt = now.replace(minute=0, second=0, microsecond=0)
        start_dt = end_dt - timedelta(days=args.days)

    logger.info(
        f"Period: {start_dt.strftime('%Y-%m-%d %H:%M')} → {end_dt.strftime('%Y-%m-%d %H:%M')} UTC"
    )

    # Fetch data
    df = fetch_recent_ohlcv(args.symbol, start_dt, end_dt)

    # Run backtest
    logger.info("Running backtest...")
    result = run_backtest_detailed(df, combo, leverage=args.leverage)

    if "error" in result:
        print(f"\n❌ Backtest failed: {result['error']}")
        sys.exit(1)

    # Print trade table
    print_trade_table(
        result, f"BACKTEST TRADES — {args.symbol} ({start_dt.date()} → {end_dt.date()})"
    )

    print("\n💡 Şimdi live bot trade loglarını yapıştır, karşılaştıralım.")
    print("   (Oracle'dan: cat ~/logs/trades.json veya Telegram geçmişi)")


if __name__ == "__main__":
    main()
