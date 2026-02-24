# -*- coding: utf-8 -*-
"""
Signal Screener — Phase 1 of Strategy Discovery Pipeline V2.
=============================================================
Lightweight signal census: checks which signals fire on the data,
counts events per period/regime, and passes ALL viable signals to
Phase 2. No backtest here — quality assessment is done by Optuna
in Phase 3.

Usage:
    python ml/signal_screener.py --symbol SOL
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.indicator_signals import _dispatch_signal  # noqa: E402
from ml.regime_detector import RegimeDetector  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("SignalScreener")

# All available signal triggers
SIGNAL_TRIGGERS = [
    "supertrend", "ema_ribbon", "hull_cross", "keltner_breakout",
    "cvd_divergence", "rsi_div", "bollinger_reversion", "vwap_dev",
    "fvg", "msb", "liquidity_sweep", "obv_divergence", "stoch_rsi",
    "squeeze_momentum", "heikin_ashi", "choppiness",
    "funding_extreme", "oi_spike",
]

# Periods to test each signal at
SCREENING_PERIODS = [7, 14, 21]

# Regimes to test in
SCREENING_REGIMES = ["trending", "ranging", "volatile", "any"]

# Minimum signal events to be considered viable
MIN_SIGNAL_EVENTS = 5


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass(frozen=True)
class SignalReport:
    """Result of counting one signal at one period in one regime."""

    signal_name: str
    period: int
    regime: str
    long_count: int
    short_count: int
    total_events: int


@dataclass(frozen=True)
class SignalSummary:
    """Aggregated summary of one signal across all periods/regimes."""

    signal_name: str
    best_period: int
    best_regime: str
    max_events: int
    avg_events: float
    total_events_any: int
    viable: bool  # fires enough signals to be worth testing


# ============================================================================
# SIGNAL COUNTING
# ============================================================================

def _count_signal(
    df: pd.DataFrame,
    signal_name: str,
    period: int,
    regime: str,
    regime_series: Optional[pd.Series] = None,
) -> SignalReport:
    """Count signal events for a given signal/period/regime combo."""
    try:
        long_sig, short_sig = _dispatch_signal(
            signal_name, df, period=period, mult=3.0, fast=period, slow=period * 3,
        )

        # Apply regime filter
        if regime != "any" and regime_series is not None:
            mask = regime_series == regime
            long_sig = long_sig & mask
            short_sig = short_sig & mask

        lcount = int(long_sig.sum())
        scount = int(short_sig.sum())

        return SignalReport(
            signal_name=signal_name, period=period, regime=regime,
            long_count=lcount, short_count=scount,
            total_events=lcount + scount,
        )

    except Exception as e:
        logger.debug(f"Signal count failed for {signal_name} (p={period}, r={regime}): {e}")
        return SignalReport(
            signal_name=signal_name, period=period, regime=regime,
            long_count=0, short_count=0, total_events=0,
        )


# ============================================================================
# REGIME COMPUTATION
# ============================================================================

def _compute_regime_series(df: pd.DataFrame) -> pd.Series:
    """Compute per-bar regime labels for the full dataset."""
    detector = RegimeDetector()
    history = detector.detect_history(df, step=4)
    regime_series = pd.Series("any", index=df.index, dtype=object)
    for ts, snap in history:
        if ts in regime_series.index:
            regime_series.loc[ts] = snap.regime
    return regime_series.replace("any", pd.NA).ffill().fillna("any")


# ============================================================================
# MAIN SCREENING
# ============================================================================

def screen_all_signals(
    df: pd.DataFrame,
    signals: list[str] | None = None,
    periods: list[int] | None = None,
    regimes: list[str] | None = None,
) -> tuple[list[SignalReport], list[SignalSummary]]:
    """Screen all signals — lightweight census (no backtest).

    Just counts how many times each signal fires per period/regime.
    Signals that produce at least MIN_SIGNAL_EVENTS events are
    marked as viable for Phase 2 combo building.
    """
    signals = signals or SIGNAL_TRIGGERS
    periods = periods or SCREENING_PERIODS
    regimes = regimes or SCREENING_REGIMES

    total = len(signals) * len(periods) * len(regimes)
    logger.info(f"Screening {len(signals)} signals × {len(periods)} periods × {len(regimes)} regimes = {total} tests")

    # Pre-compute regime series once
    logger.info("Pre-computing regime series...")
    regime_series = _compute_regime_series(df)

    regime_counts = regime_series.value_counts()
    logger.info(f"Regime distribution: {dict(regime_counts)}")

    all_reports: list[SignalReport] = []
    done = 0

    for sig in signals:
        for period in periods:
            for regime in regimes:
                report = _count_signal(df, sig, period, regime, regime_series)
                all_reports.append(report)
                done += 1
                if done % 30 == 0:
                    logger.info(f"  Progress: {done}/{total} ({done * 100 // total}%)")

    logger.info(f"Screening complete: {len(all_reports)} reports")

    # Aggregate into per-signal summaries
    summaries = _aggregate_summaries(all_reports)

    # Log results
    viable = [s for s in summaries if s.viable]
    logger.info(f"Viable signals: {len(viable)}/{len(summaries)}")
    for s in sorted(viable, key=lambda x: x.max_events, reverse=True):
        logger.info(
            f"  {s.signal_name:20s} | best_period={s.best_period:2d} | "
            f"regime={s.best_regime:10s} | events={s.max_events:5d} | "
            f"avg={s.avg_events:.0f}"
        )

    return all_reports, summaries


def _aggregate_summaries(reports: list[SignalReport]) -> list[SignalSummary]:
    """Aggregate per-signal-period-regime reports into per-signal summaries."""
    by_signal: dict[str, list[SignalReport]] = {}
    for r in reports:
        by_signal.setdefault(r.signal_name, []).append(r)

    summaries: list[SignalSummary] = []
    for signal_name, signal_reports in by_signal.items():
        # Best config by event count
        best = max(signal_reports, key=lambda r: r.total_events)
        avg_events = sum(r.total_events for r in signal_reports) / len(signal_reports)

        # Events in 'any' regime with best period
        any_reports = [r for r in signal_reports if r.regime == "any" and r.period == best.period]
        events_any = any_reports[0].total_events if any_reports else 0

        # Viable: fires enough signal events anywhere
        max_events = best.total_events
        viable = max_events >= MIN_SIGNAL_EVENTS

        summaries.append(SignalSummary(
            signal_name=signal_name,
            best_period=best.period,
            best_regime=best.regime,
            max_events=max_events,
            avg_events=round(avg_events, 1),
            total_events_any=max(events_any, max_events),
            viable=viable,
        ))

    return sorted(summaries, key=lambda s: s.max_events, reverse=True)


# ============================================================================
# I/O
# ============================================================================

def save_screening(
    reports: list[SignalReport],
    summaries: list[SignalSummary],
    output_dir: Path,
) -> Path:
    """Save screening results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase1_screening.json"

    payload = {
        "phase": 1,
        "type": "signal_census",
        "total_signals": len(SIGNAL_TRIGGERS),
        "total_tests": len(reports),
        "viable_count": sum(1 for s in summaries if s.viable),
        "min_signal_events": MIN_SIGNAL_EVENTS,
        "summaries": [asdict(s) for s in summaries],
        "reports": [asdict(r) for r in reports],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved screening to {output_path}")
    return output_path


def load_screening(path: Path) -> tuple[list[SignalReport], list[SignalSummary]]:
    """Load screening results from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    reports = [SignalReport(**r) for r in data.get("reports", [])]
    summaries = [SignalSummary(**s) for s in data.get("summaries", [])]
    return reports, summaries


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signal Screener — Phase 1: Lightweight signal census"
    )
    parser.add_argument("--symbol", type=str, default="SOL", help="Trading symbol")
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory (default: analysis/pipeline_runs/latest/)",
    )
    args = parser.parse_args()

    # Load data
    data_path = ROOT / "data" / "historical" / f"{args.symbol}USDT_15m.csv"
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    logger.info(f"Loaded {len(df):,} bars from {data_path.name}")

    # Run screening
    reports, summaries = screen_all_signals(df)

    # Save results
    output_dir = Path(args.output) if args.output else ROOT / "analysis" / "pipeline_runs" / "latest"
    save_screening(reports, summaries, output_dir)


if __name__ == "__main__":
    main()
