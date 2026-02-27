# -*- coding: utf-8 -*-
"""
Out-of-Sample Test — Fetch older data from Binance and test strategy.
=====================================================================
Fetches historical OHLCV data for a DIFFERENT time period than
training data (e.g., 3 years ago) and runs the strategy on it.

Data is NEVER saved to the historical data folder — only kept in memory
(or optionally written to a temp file that is deleted after the test).

Usage:
    python analysis/oos_test.py --input analysis/strategy_optimized_cvd_divergence_fvg.json
    python analysis/oos_test.py --input strategy.json --symbol SOL --years-ago 3 --months 6
    python analysis/oos_test.py --input strategy.json --from 2022-01-01 --to 2022-06-30
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402
from ml.indicator_signals import compute_combo_signals  # noqa: E402
from ml.regime_detector import RegimeDetector  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("OOSTest")


# ============================================================================
# DATA FETCHER (ccxt, no file I/O)
# ============================================================================

def fetch_ohlcv(
    symbol: str,
    timeframe: str = "15m",
    start_dt: datetime = None,
    end_dt: datetime = None,
    limit_per_req: int = 1000,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance Futures — no file saved.

    Args:
        symbol: e.g. "SOL"
        timeframe: "15m", "1h", etc.
        start_dt: timezone-aware UTC datetime (start of fetch window)
        end_dt: timezone-aware UTC datetime (end of fetch window)
        limit_per_req: candles per API request (max 1500 for Binance)

    Returns:
        DataFrame with OHLCV columns and DatetimeIndex (UTC).
    """
    try:
        import ccxt
    except ImportError:
        raise ImportError("ccxt not installed: pip install ccxt")

    exchange = ccxt.binanceusdm({"options": {"defaultType": "future"}})

    pair = f"{symbol.upper()}/USDT:USDT"
    tf_ms = exchange.parse_timeframe(timeframe) * 1000  # ms per candle
    since_ms = int(start_dt.timestamp() * 1000)
    until_ms = int(end_dt.timestamp() * 1000)

    all_candles: list[list] = []
    cursor = since_ms

    logger.info(f"Fetching {pair} {timeframe} [{start_dt.date()} → {end_dt.date()}]")

    while cursor < until_ms:
        try:
            candles = exchange.fetch_ohlcv(
                pair, timeframe=timeframe, since=cursor, limit=limit_per_req
            )
        except Exception as e:
            logger.warning(f"Fetch error, retrying: {e}")
            time.sleep(2)
            continue

        if not candles:
            break

        all_candles.extend(candles)
        cursor = candles[-1][0] + tf_ms

        # Rate limit
        time.sleep(0.3)

        logger.info(
            f"  Fetched {len(all_candles):,} candles "
            f"(last: {pd.Timestamp(candles[-1][0], unit='ms').date()})"
        )

        if cursor >= until_ms:
            break

    if not all_candles:
        raise RuntimeError(f"No data returned for {pair}")

    df = pd.DataFrame(
        all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()

    # Drop candles beyond end_dt
    df = df[df.index <= pd.Timestamp(end_dt)]

    logger.info(f"Total: {len(df):,} candles ({df.index[0].date()} → {df.index[-1].date()})")
    return df


# ============================================================================
# BACKTEST RUNNER
# ============================================================================

def _run_backtest(
    df: pd.DataFrame,
    combo: dict,
    leverage: int = 10,
) -> Optional[dict]:
    try:
        regime_series: Optional[pd.Series] = None
        target_regime = combo.get("regime_target", "any")

        if target_regime != "any":
            detector = RegimeDetector()
            history = detector.detect_history(df, step=4)
            if history:
                regime_series = pd.Series("any", index=df.index, dtype=object)
                for ts, snap in history:
                    if ts in regime_series.index:
                        regime_series.loc[ts] = snap.regime
                regime_series = regime_series.replace("any", pd.NA).ffill().fillna("any")

        signals = compute_combo_signals(df, combo, regime_series=regime_series)
        signals_dict = {
            ts: sig
            for ts, sig in signals.items()
            if isinstance(sig, str) and sig in ("LONG", "SHORT")
        }

        if len(signals_dict) < 3:
            logger.warning("Very few signals generated on this period")
            if len(signals_dict) == 0:
                return None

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

        if isinstance(result, dict) and "error" in result:
            return None
        return result

    except Exception as e:
        logger.error(f"Backtest error: {e}", exc_info=True)
        return None


# ============================================================================
# REPORT
# ============================================================================

def print_report(
    result: dict,
    period_label: str,
    training_label: str,
    n_signals: int,
) -> None:
    n_trades = result.get("total_trades", 0)
    pnl = result.get("total_pnl_pct", 0.0)
    sharpe = result.get("sharpe_ratio", 0.0)
    dd = result.get("max_drawdown", 0.0)
    wr = result.get("win_rate", 0.0)
    pf = result.get("profit_factor", 0.0)
    reason_counts = result.get("reason_counts", {})

    verdict = ""
    if n_trades < 10:
        verdict = "⚠️  Çok az trade — yorum yapmak güç"
    elif pnl > 20 and sharpe > 0.5:
        verdict = "✅ OOS döneminde strateji çalışıyor"
    elif pnl > 0:
        verdict = "🟡 OOS döneminde hafif kârlı — sınırda"
    else:
        verdict = "❌ OOS döneminde zarar — overfit şüphesi"

    print("\n" + "=" * 70)
    print("OUT-OF-SAMPLE TEST RAPORU")
    print("=" * 70)
    print(f"  Training veri : {training_label}")
    print(f"  OOS dönemi    : {period_label}")
    print(f"  Sinyaller     : {n_signals}")
    print(f"  Trades        : {n_trades}")
    print()
    print(f"  PnL           : {pnl:+.2f}%")
    print(f"  Sharpe        : {sharpe:.4f}")
    print(f"  Max DD        : {dd:.2f}%")
    print(f"  Win Rate      : {wr:.1f}%")
    print(f"  Profit Factor : {pf:.2f}")
    print()
    if reason_counts:
        print("  Exit reasons  :", {k: v for k, v in sorted(reason_counts.items())})
    print()
    print(f"  KARAR: {verdict}")
    print("=" * 70)


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-sample strategy test")
    parser.add_argument("--input", type=str, required=True, help="Strategy JSON path")
    parser.add_argument("--symbol", type=str, default="SOL", help="Trading symbol")
    parser.add_argument("--leverage", type=int, default=10, help="Leverage")
    parser.add_argument(
        "--years-ago", type=float, default=3.0,
        help="How many years ago to start OOS window (default: 3)"
    )
    parser.add_argument(
        "--months", type=int, default=6,
        help="OOS window duration in months (default: 6)"
    )
    parser.add_argument(
        "--from", dest="from_date", type=str, default=None,
        help="Manual start date (YYYY-MM-DD), overrides --years-ago"
    )
    parser.add_argument(
        "--to", dest="to_date", type=str, default=None,
        help="Manual end date (YYYY-MM-DD)"
    )
    args = parser.parse_args()

    # Load strategy
    input_path = Path(args.input)
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    combo = data.get("combo")
    if combo is None:
        raise ValueError(f"No 'combo' in {input_path}")

    trigger = combo.get("signal_trigger", "?")
    extra = combo.get("extra_triggers", [])
    label = f"{trigger}+{'+'.join(str(t) for t in extra)}" if extra else trigger
    logger.info(f"Strategy: {label}")

    # Determine OOS period
    now = datetime.now(timezone.utc)
    if args.from_date:
        start_dt = datetime.strptime(args.from_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = (
            datetime.strptime(args.to_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if args.to_date
            else start_dt + timedelta(days=30 * args.months)
        )
    else:
        end_dt = now - timedelta(days=365 * args.years_ago)
        start_dt = end_dt - timedelta(days=30 * args.months)

    period_label = f"{start_dt.date()} → {end_dt.date()}"

    # Infer training data period (current historical file)
    hist_path = ROOT / "data" / "historical" / f"{args.symbol.upper()}USDT_15m.csv"
    if hist_path.exists():
        training_label = f"{hist_path.name} (training, untouched)"
    else:
        training_label = "unknown"

    # Fetch OOS data — never saved to historical folder
    df = fetch_ohlcv(
        symbol=args.symbol,
        timeframe="15m",
        start_dt=start_dt,
        end_dt=end_dt,
    )

    # Generate signals to count
    logger.info("Computing signals on OOS data...")
    from ml.indicator_signals import compute_combo_signals
    signals = compute_combo_signals(df, combo, regime_series=None)
    signals_dict = {
        ts: sig for ts, sig in signals.items()
        if isinstance(sig, str) and sig in ("LONG", "SHORT")
    }
    logger.info(f"OOS signals: {len(signals_dict)} ({sum(1 for v in signals_dict.values() if v == 'LONG')} LONG, {sum(1 for v in signals_dict.values() if v == 'SHORT')} SHORT)")

    # Run backtest on OOS data
    logger.info("Running OOS backtest...")
    result = _run_backtest(df, combo, leverage=args.leverage)

    if result is None:
        logger.error("OOS backtest produced no result")
        sys.exit(1)

    print_report(result, period_label, training_label, len(signals_dict))


if __name__ == "__main__":
    main()
