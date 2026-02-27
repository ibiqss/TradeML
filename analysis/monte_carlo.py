# -*- coding: utf-8 -*-
"""
Monte Carlo Simulation — Strategy Robustness Validator.
========================================================
Shuffles trade PnL order N times to build confidence intervals.
Answers: "Is the equity curve from skill or lucky trade ordering?"

Usage:
    python analysis/monte_carlo.py --input analysis/strategy_optimized_cvd_divergence_fvg.json
    python analysis/monte_carlo.py --input strategy.json --symbol ETH --sims 2000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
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
logger = logging.getLogger("MonteCarlo")


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo simulation result."""
    n_simulations: int
    n_trades: int
    original_pnl_pct: float
    original_sharpe: float
    original_max_dd: float
    # Distribution stats
    mean_pnl_pct: float
    median_pnl_pct: float
    std_pnl_pct: float
    p5_pnl_pct: float
    p25_pnl_pct: float
    p75_pnl_pct: float
    p95_pnl_pct: float
    # Max drawdown distribution
    mean_max_dd: float
    p95_max_dd: float
    # Confidence
    pct_profitable: float  # % of sims that ended in profit
    pct_beat_baseline: float  # % of sims that beat original PnL
    edge_confidence: str  # "strong", "moderate", "weak", "none"


# ============================================================================
# BACKTEST RUNNER (mirrors parameter_optimizer)
# ============================================================================

def _run_backtest(
    df: pd.DataFrame,
    combo: dict,
    leverage: int = 10,
) -> Optional[dict]:
    """Run backtest and return result with trade list."""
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

        if len(signals_dict) < 5:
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
        logger.error(f"Backtest error: {e}")
        return None


# ============================================================================
# MONTE CARLO ENGINE
# ============================================================================

def simulate(
    trades: list[dict],
    initial_capital: float = 10_000.0,
    n_sims: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap Monte Carlo: sample trades WITH REPLACEMENT.

    Why bootstrap instead of shuffle?
    Shuffle produces identical final PnL (addition/multiplication
    are commutative — a*b*c = c*a*b). Bootstrap randomly includes
    some trades multiple times and excludes others, creating genuine
    variance in outcomes. This tests: "if different trades had fired,
    would I still be profitable?"

    Returns:
        final_pnls: array of final PnL% for each simulation
        max_dds: array of max drawdown% for each simulation
    """
    rng = np.random.default_rng(seed)

    # Use absolute PnL (dollar amounts) — independent of equity path
    pnl_abs = np.array([t["pnl"] for t in trades], dtype=np.float64)
    n_trades = len(pnl_abs)

    final_pnls = np.empty(n_sims, dtype=np.float64)
    max_dds = np.empty(n_sims, dtype=np.float64)

    for i in range(n_sims):
        # Bootstrap: sample N trades WITH replacement from the pool
        indices = rng.integers(0, n_trades, size=n_trades)
        sampled = pnl_abs[indices]

        # Build equity curve (additive — fixed size mode)
        equity = initial_capital
        peak = equity
        worst_dd = 0.0

        for pnl in sampled:
            equity += pnl
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak * 100.0 if peak > 0 else 0.0
            if dd > worst_dd:
                worst_dd = dd

        final_pnls[i] = (equity - initial_capital) / initial_capital * 100.0
        max_dds[i] = worst_dd

    return final_pnls, max_dds


def run_monte_carlo(
    combo: dict,
    df: pd.DataFrame,
    n_sims: int = 1000,
    leverage: int = 10,
) -> Optional[MonteCarloResult]:
    """Run full Monte Carlo analysis on a strategy."""

    # Step 1: Run backtest to get trades
    logger.info("Running backtest...")
    result = _run_backtest(df, combo, leverage=leverage)
    if result is None:
        logger.error("Backtest failed — no trades")
        return None

    trades_df = result.get("trades")
    if trades_df is None or len(trades_df) == 0:
        logger.error("No trades in backtest result")
        return None

    trades = trades_df.to_dict("records") if hasattr(trades_df, "to_dict") else trades_df
    n_trades = len(trades)
    original_pnl = float(result.get("total_pnl_pct", 0.0))
    original_sharpe = float(result.get("sharpe_ratio", 0.0))
    original_dd = float(result.get("max_drawdown", 0.0))

    logger.info(f"Backtest: {n_trades} trades | PnL: {original_pnl:+.1f}% | "
                f"Sharpe: {original_sharpe:.2f} | DD: {original_dd:.1f}%")

    # Step 2: Monte Carlo simulation
    logger.info(f"Running {n_sims} Monte Carlo simulations...")
    final_pnls, max_dds = simulate(trades, n_sims=n_sims)

    # Step 3: Compute statistics
    pct_profitable = float(np.mean(final_pnls > 0) * 100)
    pct_beat_baseline = float(np.mean(final_pnls >= original_pnl) * 100)

    # Edge confidence classification
    if pct_profitable >= 95:
        confidence = "STRONG ✅"
    elif pct_profitable >= 80:
        confidence = "moderate 🟡"
    elif pct_profitable >= 60:
        confidence = "weak ⚠️"
    else:
        confidence = "NONE ❌"

    mc_result = MonteCarloResult(
        n_simulations=n_sims,
        n_trades=n_trades,
        original_pnl_pct=round(original_pnl, 2),
        original_sharpe=round(original_sharpe, 4),
        original_max_dd=round(original_dd, 2),
        mean_pnl_pct=round(float(np.mean(final_pnls)), 2),
        median_pnl_pct=round(float(np.median(final_pnls)), 2),
        std_pnl_pct=round(float(np.std(final_pnls)), 2),
        p5_pnl_pct=round(float(np.percentile(final_pnls, 5)), 2),
        p25_pnl_pct=round(float(np.percentile(final_pnls, 25)), 2),
        p75_pnl_pct=round(float(np.percentile(final_pnls, 75)), 2),
        p95_pnl_pct=round(float(np.percentile(final_pnls, 95)), 2),
        mean_max_dd=round(float(np.mean(max_dds)), 2),
        p95_max_dd=round(float(np.percentile(max_dds, 95)), 2),
        pct_profitable=round(pct_profitable, 1),
        pct_beat_baseline=round(pct_beat_baseline, 1),
        edge_confidence=confidence,
    )

    return mc_result


# ============================================================================
# CLI OUTPUT
# ============================================================================

def print_report(mc: MonteCarloResult) -> None:
    """Print Monte Carlo report to console."""
    print("\n" + "=" * 70)
    print("MONTE CARLO SİMÜLASYON RAPORU")
    print("=" * 70)

    print(f"\n📊 Backtest Sonuçları (Gerçek Sıra)")
    print(f"   Trades     : {mc.n_trades}")
    print(f"   PnL        : {mc.original_pnl_pct:+.2f}%")
    print(f"   Sharpe     : {mc.original_sharpe:.4f}")
    print(f"   Max DD     : {mc.original_max_dd:.2f}%")

    print(f"\n🎲 Monte Carlo ({mc.n_simulations:,} simülasyon)")
    print(f"   Mean PnL   : {mc.mean_pnl_pct:+.2f}%")
    print(f"   Median PnL : {mc.median_pnl_pct:+.2f}%")
    print(f"   Std Dev    : {mc.std_pnl_pct:.2f}%")

    print(f"\n📈 PnL Dağılımı (Confidence Interval)")
    print(f"    5th pctl  : {mc.p5_pnl_pct:+.2f}%  ← en kötü %5")
    print(f"   25th pctl  : {mc.p25_pnl_pct:+.2f}%")
    print(f"   50th pctl  : {mc.median_pnl_pct:+.2f}%  ← median")
    print(f"   75th pctl  : {mc.p75_pnl_pct:+.2f}%")
    print(f"   95th pctl  : {mc.p95_pnl_pct:+.2f}%  ← en iyi %5")

    print(f"\n📉 Drawdown Risk")
    print(f"   Ortalama DD: {mc.mean_max_dd:.2f}%")
    print(f"   95th DD    : {mc.p95_max_dd:.2f}%  ← en kötü %5 senaryoda DD")

    print(f"\n{'=' * 70}")
    print(f"🎯 SONUÇ")
    print(f"   Kârlı simülasyon : {mc.pct_profitable:.1f}%")
    print(f"   Baseline'ı geçen : {mc.pct_beat_baseline:.1f}%")
    print(f"   Edge güveni      : {mc.edge_confidence}")

    if mc.pct_profitable >= 95:
        print(f"\n   ✅ Trade sırasından bağımsız olarak strateji kârlı.")
        print(f"      Gerçek bir edge var — live'a geçilebilir.")
    elif mc.pct_profitable >= 80:
        print(f"\n   🟡 Strateji çoğu senaryoda kârlı ama sıraya biraz bağımlı.")
        print(f"      Paper trade ile doğrula, sonra küçük position'la live.")
    elif mc.pct_profitable >= 60:
        print(f"\n   ⚠️ Strateji sıraya bağımlı — birkaç iyi trade çıkarsa kârlı.")
        print(f"      Risk yönetimi kritik. Daha fazla optimizasyon veya")
        print(f"      parametre sadeleştirmesi düşün.")
    else:
        print(f"\n   ❌ Strateji trade sırasına çok bağımlı — güvenilir edge yok.")
        print(f"      Overfitting olabilir, stratejide temelden değişiklik gerek.")
    print("=" * 70)


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monte Carlo simulation for strategy robustness"
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to strategy JSON",
    )
    parser.add_argument("--symbol", type=str, default="SOL", help="Trading symbol")
    parser.add_argument("--sims", type=int, default=1000, help="Number of simulations")
    parser.add_argument("--leverage", type=int, default=10, help="Leverage")
    parser.add_argument("--out", type=str, default=None, help="Save results to JSON")
    args = parser.parse_args()

    # Load strategy
    input_path = Path(args.input)
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    combo = data.get("combo")
    if combo is None:
        raise ValueError(f"No 'combo' key in {input_path}")

    trigger = combo.get("signal_trigger", "?")
    extra = combo.get("extra_triggers", [])
    label = f"{trigger}+{'+'.join(str(t) for t in extra)}" if extra else trigger
    logger.info(f"Strategy: {label}")

    # Load data
    data_path = ROOT / "data" / "historical" / f"{args.symbol.upper()}USDT_15m.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found: {data_path}")

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    logger.info(f"Loaded {len(df):,} bars from {data_path.name}")

    # Run Monte Carlo
    mc_result = run_monte_carlo(
        combo, df, n_sims=args.sims, leverage=args.leverage,
    )

    if mc_result is None:
        logger.error("Monte Carlo failed — no valid backtest")
        sys.exit(1)

    # Print report
    print_report(mc_result)

    # Save JSON if requested
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(mc_result), f, indent=2, ensure_ascii=False)
        logger.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
