# -*- coding: utf-8 -*-
"""
Combo Builder — Phase 2 of Strategy Discovery Pipeline V2.
============================================================
Takes Phase 1 screening results, computes signal correlation matrix,
and systematically builds multi-signal combos from uncorrelated signals.

Usage:
    python ml/combo_builder.py --symbol SOL
    python ml/combo_builder.py --input analysis/pipeline_runs/latest/phase1_screening.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402
from analysis.scoring import score_result, FIXED_PARAMS, PIPELINE_BT_DEFAULTS  # noqa: E402
from ml.indicator_signals import _dispatch_signal, compute_combo_signals  # noqa: E402
from ml.regime_detector import RegimeDetector  # noqa: E402
from ml.signal_screener import (  # noqa: E402
    SignalSummary,
    load_screening,
    _compute_regime_series,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ComboBuilder")

# Max signals in one combo
MAX_COMBO_SIZE = 4
MIN_COMBO_SIZE = 2

# Correlation threshold: below this = compatible
CORRELATION_THRESHOLD = 0.60

# Top N combos to send to Phase 3
TOP_COMBOS = 20


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass(frozen=True)
class ComboCandidate:
    """A multi-signal combo with backtest results."""

    primary: str
    confirmations: tuple[str, ...]
    regime: str
    primary_period: int
    confirm_periods: tuple[int, ...]
    sharpe: float
    total_pnl_pct: float
    win_rate: float
    max_drawdown: float
    profit_factor: float
    total_trades: int
    score: float
    correlation_avg: float  # avg pairwise correlation (lower = better)


# ============================================================================
# CORRELATION MATRIX
# ============================================================================

def compute_signal_correlation(
    df: pd.DataFrame,
    viable_signals: list[SignalSummary],
) -> pd.DataFrame:
    """Compute pairwise signal correlation matrix.

    For each signal pair, measures how often they fire together
    (Jaccard similarity of signal bars).
    """
    signal_names = [s.signal_name for s in viable_signals]
    signal_periods = {s.signal_name: s.best_period for s in viable_signals}

    logger.info(f"Computing correlation for {len(signal_names)} signals...")

    # Generate binary signal series for each signal
    signal_series: dict[str, pd.Series] = {}
    for sig in signal_names:
        period = signal_periods.get(sig, 14)
        try:
            long_sig, short_sig = _dispatch_signal(
                sig, df, period=period, mult=3.0,
                fast=period, slow=period * 3,
            )
            # Combined: any signal fire
            combined = (long_sig | short_sig).astype(int)
            signal_series[sig] = combined
        except Exception as e:
            logger.warning(f"Could not compute signal for {sig}: {e}")

    # Build correlation matrix using Jaccard similarity
    n = len(signal_names)
    corr_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                corr_matrix[i, j] = 1.0
                continue
            sig_i = signal_series.get(signal_names[i])
            sig_j = signal_series.get(signal_names[j])
            if sig_i is None or sig_j is None:
                corr_matrix[i, j] = 0.0
                continue

            # Jaccard: intersection / union
            both = (sig_i & sig_j).sum()
            either = (sig_i | sig_j).sum()
            corr_matrix[i, j] = both / max(either, 1)

    corr_df = pd.DataFrame(corr_matrix, index=signal_names, columns=signal_names)

    # Log highly correlated pairs
    for i in range(n):
        for j in range(i + 1, n):
            if corr_matrix[i, j] > CORRELATION_THRESHOLD:
                logger.info(
                    f"  HIGH CORR: {signal_names[i]} × {signal_names[j]} = "
                    f"{corr_matrix[i, j]:.3f} (skip combo)"
                )

    return corr_df


# ============================================================================
# COMBO GENERATION
# ============================================================================

def generate_combos(
    viable: list[SignalSummary],
    corr_matrix: pd.DataFrame,
    max_size: int = MAX_COMBO_SIZE,
) -> list[dict]:
    """Generate candidate combos from uncorrelated viable signals.

    Returns list of combo dicts ready for backtesting.
    """
    signal_names = [s.signal_name for s in viable]
    signal_periods = {s.signal_name: s.best_period for s in viable}
    signal_events = {s.signal_name: s.max_events for s in viable}

    candidates: list[dict] = []

    # Generate all combos of size 2, 3, 4
    for size in range(MIN_COMBO_SIZE, max_size + 1):
        for combo_signals in combinations(signal_names, size):
            # Check all pairwise correlations
            corrs = []
            skip = False
            for i in range(len(combo_signals)):
                for j in range(i + 1, len(combo_signals)):
                    sig_i, sig_j = combo_signals[i], combo_signals[j]
                    if sig_i in corr_matrix.index and sig_j in corr_matrix.columns:
                        c = corr_matrix.loc[sig_i, sig_j]
                        corrs.append(c)
                        if c > CORRELATION_THRESHOLD:
                            skip = True
                            break
                if skip:
                    break

            if skip:
                continue

            avg_corr = sum(corrs) / max(len(corrs), 1)

            # Primary = highest event count, rest = confirmations
            sorted_sigs = sorted(combo_signals, key=lambda s: signal_events.get(s, 0), reverse=True)
            primary = sorted_sigs[0]
            confirmations = tuple(sorted_sigs[1:])

            primary_events = float(signal_events.get(primary, 0))
            confirm_events = float(np.mean([signal_events.get(s, 0) for s in confirmations])) if confirmations else 0.0
            heuristic_score = (primary_events * 0.7 + confirm_events * 0.3) / max(1.0, (1.0 + avg_corr * 2.0))

            candidates.append({
                "signal_trigger": primary,
                "extra_triggers": list(confirmations),
                "signal_period": signal_periods.get(primary, 14),
                "extra_periods": [signal_periods.get(s, 14) for s in confirmations],
                "regime_target": "any",  # Phase 3 will optimize
                "confirm_window": 3,
                "avg_correlation": round(avg_corr, 4),
                "heuristic_score": round(float(heuristic_score), 4),
                # Use defaults for exit params (Phase 3 optimizes these)
                "hard_stop_loss_atr": 2.5,
                "tp_atr_mult": 4.0,
                "trailing_activation_atr": 2.5,
                "trailing_step_atr": 0.5,
                "signal_fast_period": signal_periods.get(primary, 14),
                "signal_slow_period": signal_periods.get(primary, 14) * 3,
                "signal_mult": 3.0,
                "max_bars": 30,
                "cooldown_bars": 3,
            })

    logger.info(f"Generated {len(candidates)} candidate combos (size {MIN_COMBO_SIZE}-{max_size})")
    return candidates


# ============================================================================
# COMBO RANKING (Quick Backtest)
# ============================================================================

def rank_combos(
    candidates: list[dict],
    df: pd.DataFrame,
    top_n: int = TOP_COMBOS,
    max_candidates: int = 700,
) -> list[ComboCandidate]:
    """Backtest candidate combos and rank by score.

    Uses heuristic pre-ranking to cap expensive backtests for speed.
    """
    if max_candidates and len(candidates) > max_candidates:
        sorted_candidates = sorted(
            candidates,
            key=lambda c: float(c.get("heuristic_score", 0.0)),
            reverse=True,
        )
        candidates = sorted_candidates[: int(max_candidates)]
        logger.info(f"Phase2 speed cap: evaluating top {len(candidates)} heuristic candidates")

    logger.info(f"Backtesting {len(candidates)} combos...")

    regime_series = _compute_regime_series(df)
    results: list[ComboCandidate] = []

    for idx, combo in enumerate(candidates):
        if (idx + 1) % 50 == 0:
            logger.info(f"  Progress: {idx + 1}/{len(candidates)}")

        try:
            signals = compute_combo_signals(df, combo, regime_series=regime_series)
            signals_dict = {
                ts: sig for ts, sig in signals.items()
                if isinstance(sig, str) and sig in ("LONG", "SHORT")
            }

            if len(signals_dict) < 5:
                continue

            bt = OptimizedBacktest(
                initial_capital=FIXED_PARAMS["initial_capital"],
                risk_per_trade=FIXED_PARAMS["risk_per_trade"],
                leverage=FIXED_PARAMS["leverage"],
                fee_rate=FIXED_PARAMS["fee_rate"],
                loss_streak_trades=FIXED_PARAMS["loss_streak_trades"],
                loss_streak_pnl_pct=FIXED_PARAMS["loss_streak_pnl_pct"],
                **PIPELINE_BT_DEFAULTS,
            )
            bt._external_signals = signals_dict
            result = bt.run(df)

            if result is None or result.get("total_trades", 0) < 5:
                continue

            s = score_result(result, n_bars=len(df))
            if s <= -999.0:
                continue

            results.append(ComboCandidate(
                primary=combo["signal_trigger"],
                confirmations=tuple(combo["extra_triggers"]),
                regime=combo["regime_target"],
                primary_period=combo["signal_period"],
                confirm_periods=tuple(combo["extra_periods"]),
                sharpe=round(float(result.get("sharpe_ratio", 0.0)), 4),
                total_pnl_pct=round(float(result.get("total_pnl_pct", 0.0)), 2),
                win_rate=round(float(result.get("win_rate", 0.0)), 2),
                max_drawdown=round(float(result.get("max_drawdown", 0.0)), 2),
                profit_factor=round(float(result.get("profit_factor", 0.0)), 4),
                total_trades=int(result.get("total_trades", 0)),
                score=round(s, 6),
                correlation_avg=combo.get("avg_correlation", 0.0),
            ))

        except Exception as e:
            logger.debug(f"Combo backtest failed: {e}")
            continue

    # Sort by score
    results.sort(key=lambda r: r.score, reverse=True)
    top = results[:top_n]

    logger.info(f"Ranked {len(results)} successful combos, top {len(top)} selected:")
    for i, r in enumerate(top[:10]):
        label = f"{r.primary}+{'+'.join(r.confirmations)}"
        logger.info(
            f"  #{i+1:2d} {label:40s} | score={r.score:.4f} | "
            f"sharpe={r.sharpe:.2f} | pnl={r.total_pnl_pct:+.1f}% | "
            f"wr={r.win_rate:.1f}% | corr={r.correlation_avg:.3f}"
        )

    return top


# ============================================================================
# I/O
# ============================================================================

def save_combos(combos: list[ComboCandidate], corr_matrix: pd.DataFrame, output_dir: Path) -> Path:
    """Save combo ranking and correlation matrix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase2_combos.json"

    payload = {
        "phase": 2,
        "total_combos_ranked": len(combos),
        "correlation_threshold": CORRELATION_THRESHOLD,
        "combos": [asdict(c) for c in combos],
        "correlation_matrix": {
            "signals": corr_matrix.index.tolist(),
            "matrix": corr_matrix.values.tolist(),
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved combos to {output_path}")
    return output_path


def load_combos(path: Path) -> list[ComboCandidate]:
    """Load combo results from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [ComboCandidate(**c) for c in data.get("combos", [])]


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combo Builder — Phase 2 of Strategy Discovery Pipeline"
    )
    parser.add_argument("--symbol", type=str, default="SOL")
    parser.add_argument("--input", type=str, default=None, help="Phase 1 screening JSON")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--top", type=int, default=TOP_COMBOS, help="Top N combos to keep")
    parser.add_argument("--max-candidates", type=int, default=700, help="Max heuristic-ranked candidates to fully backtest")
    args = parser.parse_args()

    # Load Phase 1 results
    input_path = (
        Path(args.input) if args.input
        else ROOT / "analysis" / "pipeline_runs" / "latest" / "phase1_screening.json"
    )
    if not input_path.exists():
        logger.error(f"Phase 1 results not found: {input_path}")
        sys.exit(1)

    _, summaries = load_screening(input_path)
    viable = [s for s in summaries if s.viable]
    logger.info(f"Loaded {len(viable)} viable signals from Phase 1")

    if len(viable) < 2:
        logger.error("Need at least 2 viable signals to build combos")
        sys.exit(1)

    # Load data
    data_path = ROOT / "data" / "historical" / f"{args.symbol}USDT_15m.csv"
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    logger.info(f"Loaded {len(df):,} bars")

    # Phase 2a: Correlation matrix
    corr_matrix = compute_signal_correlation(df, viable)

    # Phase 2b: Generate combos
    candidates = generate_combos(viable, corr_matrix)

    # Phase 2c: Rank combos
    ranked = rank_combos(candidates, df, top_n=args.top, max_candidates=args.max_candidates)

    # Save
    output_dir = Path(args.output) if args.output else ROOT / "analysis" / "pipeline_runs" / "latest"
    save_combos(ranked, corr_matrix, output_dir)


if __name__ == "__main__":
    main()
