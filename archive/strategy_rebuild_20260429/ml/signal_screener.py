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

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.indicator_signals import _dispatch_signal, get_signal_profile  # noqa: E402
from ml.regime_detector import RegimeDetector  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("SignalScreener")

# All available signal triggers
SIGNAL_TRIGGERS = [
    "supertrend",
    "ema_ribbon",
    "hull_cross",
    "keltner_breakout",
    "cvd_divergence",
    "rsi_div",
    "bollinger_reversion",
    "vwap_dev",
    "fvg",
    "msb",
    "liquidity_sweep",
    "obv_divergence",
    "stoch_rsi",
    "squeeze_momentum",
    "heikin_ashi",
    "choppiness",
    "funding_extreme",
    "oi_spike",
]

# Periods to test each signal at
SCREENING_PERIODS = [5, 7, 10, 14, 21, 28]

# Regimes to test in
SCREENING_REGIMES = ["trending", "ranging", "volatile", "any"]

# Minimum signal events to be considered viable
MIN_SIGNAL_EVENTS = 5
SCREENING_FORWARD_BARS = 4
SCREENING_COST_RATE = 0.0020  # fee + slippage + spread proxy
MIN_SIGNAL_EDGE_BPS = 1.0
CORE_CONFIDENCE_MIN = 0.55
SPECULATIVE_CONFIDENCE_MIN = 0.28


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
    long_expectancy_bps: float = 0.0
    short_expectancy_bps: float = 0.0
    dominant_edge_bps: float = 0.0
    sample_count_long: int = 0
    sample_count_short: int = 0
    edge_confidence: float = 0.0
    tested_horizon_bars: int = 0
    profile_family: str = "generic"
    signal_class: str = "reject"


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
    long_edge_bps: float = 0.0
    short_edge_bps: float = 0.0
    dominant_edge_bps: float = 0.0
    quality_score: float = 0.0
    dominant_side: str = "mixed"
    signal_class: str = "reject"
    edge_confidence: float = 0.0
    sample_count_long: int = 0
    sample_count_short: int = 0
    tested_horizon_bars: int = 0
    profile_family: str = "generic"
    min_required_total_events: int = 0
    min_required_side_events: int = 0
    allowed_roles: tuple[str, ...] = ()
    role_recommendation: str = "reject"
    quarantine: bool = False


# ============================================================================
# SIGNAL COUNTING
# ============================================================================


def _compute_edge_confidence(
    total_events: int, dominant_edge_bps: float, profile: dict
) -> float:
    min_total = max(int(profile.get("min_total_events", 20)), 1)
    min_edge = max(float(profile.get("min_edge_bps", 4.0)), 0.1)
    sample_factor = min(total_events / float(min_total), 1.25)
    edge_factor = min(max(dominant_edge_bps, 0.0) / min_edge, 1.5)
    confidence = 0.55 * min(sample_factor, 1.0) + 0.45 * min(edge_factor, 1.0)
    if dominant_edge_bps <= 0:
        confidence *= 0.25
    return round(float(confidence), 6)


def _classify_signal(
    total_events: int,
    side_events: int,
    dominant_edge_bps: float,
    confidence: float,
    profile: dict,
) -> str:
    min_total = int(profile.get("min_total_events", 20))
    min_side = int(profile.get("min_side_events", 8))
    min_edge = float(profile.get("min_edge_bps", 4.0))

    if total_events < MIN_SIGNAL_EVENTS:
        return "reject"
    if dominant_edge_bps < min_edge:
        return "reject"
    if side_events < min_side:
        if confidence >= SPECULATIVE_CONFIDENCE_MIN and total_events >= max(
            MIN_SIGNAL_EVENTS, min_side
        ):
            return "speculative"
        return "reject"
    if total_events >= min_total and confidence >= CORE_CONFIDENCE_MIN:
        return "core"
    if (
        total_events >= max(MIN_SIGNAL_EVENTS, min_total // 2)
        and confidence >= SPECULATIVE_CONFIDENCE_MIN
    ):
        return "speculative"
    return "reject"


def _count_signal(
    df: pd.DataFrame,
    signal_name: str,
    period: int,
    regime: str,
    regime_series: Optional[pd.Series] = None,
) -> SignalReport:
    """Count signal events for a given signal/period/regime combo."""
    profile = get_signal_profile(signal_name)
    horizon = int(profile["screening_horizon_bars"])
    try:
        long_sig, short_sig = _dispatch_signal(
            signal_name,
            df,
            period=period,
            mult=3.0,
            fast=period,
            slow=period * 3,
        )

        if regime != "any" and regime_series is not None:
            mask = regime_series == regime
            long_sig = long_sig & mask
            short_sig = short_sig & mask

        # Measure from actual entry bar (signal fires bar[i], entry at bar[i+1])
        entry_price = df["close"].shift(-1)
        future_close = df["close"].shift(-1 - horizon)
        forward_ret = (future_close / entry_price) - 1.0
        long_expectancy = 0.0
        short_expectancy = 0.0
        lcount = int(long_sig.sum())
        scount = int(short_sig.sum())

        if lcount:
            long_expectancy = (
                float(
                    ((forward_ret - SCREENING_COST_RATE).where(long_sig))
                    .dropna()
                    .mean()
                    or 0.0
                )
                * 10000.0
            )
        if scount:
            short_expectancy = (
                float(
                    (((-forward_ret) - SCREENING_COST_RATE).where(short_sig))
                    .dropna()
                    .mean()
                    or 0.0
                )
                * 10000.0
            )

        total_events = lcount + scount
        dominant_edge = max(long_expectancy, short_expectancy)
        dominant_side_events = max(lcount, scount)
        confidence = _compute_edge_confidence(total_events, dominant_edge, profile)
        signal_class = _classify_signal(
            total_events, dominant_side_events, dominant_edge, confidence, profile
        )

        return SignalReport(
            signal_name=signal_name,
            period=period,
            regime=regime,
            long_count=lcount,
            short_count=scount,
            total_events=total_events,
            long_expectancy_bps=round(long_expectancy, 4),
            short_expectancy_bps=round(short_expectancy, 4),
            dominant_edge_bps=round(dominant_edge, 4),
            sample_count_long=lcount,
            sample_count_short=scount,
            edge_confidence=confidence,
            tested_horizon_bars=horizon,
            profile_family=profile["family"],
            signal_class=signal_class,
        )

    except Exception as e:
        logger.debug(
            f"Signal count failed for {signal_name} (p={period}, r={regime}): {e}"
        )
        return SignalReport(
            signal_name=signal_name,
            period=period,
            regime=regime,
            long_count=0,
            short_count=0,
            total_events=0,
            long_expectancy_bps=0.0,
            short_expectancy_bps=0.0,
            dominant_edge_bps=0.0,
            sample_count_long=0,
            sample_count_short=0,
            edge_confidence=0.0,
            tested_horizon_bars=horizon,
            profile_family=profile["family"],
            signal_class="reject",
        )


# ============================================================================
# REGIME COMPUTATION
# ============================================================================


def _compute_regime_series(df: pd.DataFrame) -> pd.Series:
    """Compute per-bar regime labels for the full dataset."""
    detector = RegimeDetector()
    history = detector.detect_history(df, step=2)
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
    logger.info(
        f"Screening {len(signals)} signals × {len(periods)} periods × {len(regimes)} regimes = {total} tests"
    )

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
    class_rank = {"core": 2, "speculative": 1, "reject": 0}
    for s in sorted(
        viable,
        key=lambda x: (class_rank.get(x.signal_class, 0), x.quality_score),
        reverse=True,
    ):
        logger.info(
            f"  {s.signal_name:20s} | class={s.signal_class:11s} | family={s.profile_family:10s} | "
            f"period={s.best_period:2d} | regime={s.best_regime:10s} | events={s.max_events:4d} | "
            f"edge={s.dominant_edge_bps:+.1f}bps | conf={s.edge_confidence:.3f}"
        )

    return all_reports, summaries


def _aggregate_summaries(reports: list[SignalReport]) -> list[SignalSummary]:
    """Aggregate per-signal-period-regime reports into per-signal summaries."""
    by_signal: dict[str, list[SignalReport]] = {}
    for r in reports:
        by_signal.setdefault(r.signal_name, []).append(r)

    summaries: list[SignalSummary] = []
    class_rank = {"core": 2, "speculative": 1, "reject": 0}
    for signal_name, signal_reports in by_signal.items():
        profile = get_signal_profile(signal_name)
        best = max(
            signal_reports,
            key=lambda r: (
                class_rank.get(r.signal_class, 0),
                r.edge_confidence,
                r.dominant_edge_bps,
                r.total_events,
            ),
        )
        avg_events = sum(r.total_events for r in signal_reports) / len(signal_reports)
        any_reports = [
            r for r in signal_reports if r.regime == "any" and r.period == best.period
        ]
        events_any = any_reports[0].total_events if any_reports else best.total_events
        dominant_side = (
            "long" if best.long_expectancy_bps >= best.short_expectancy_bps else "short"
        )
        edge_confidence = (
            best.edge_confidence
            if float(best.edge_confidence or 0.0) > 0
            else _compute_edge_confidence(
                best.total_events, best.dominant_edge_bps, profile
            )
        )
        quality_score = round(
            edge_confidence
            * max(best.dominant_edge_bps, 0.0)
            / max(profile["min_edge_bps"], 1.0),
            6,
        )
        signal_class = (
            best.signal_class
            if best.signal_class != "reject"
            else _classify_signal(
                best.total_events,
                max(best.long_count, best.short_count),
                best.dominant_edge_bps,
                edge_confidence,
                profile,
            )
        )
        viable = signal_class in {"core", "speculative"}
        allowed_roles = tuple(profile.get("allowed_roles", []))
        quarantine = bool(profile.get("quarantine", False))
        if not viable:
            role_recommendation = "reject"
        elif quarantine and "confirmation" in allowed_roles:
            role_recommendation = "confirmation"
        elif signal_class == "core" and "primary" in allowed_roles:
            role_recommendation = "primary"
        elif "confirmation" in allowed_roles:
            role_recommendation = "confirmation"
        elif "filter" in allowed_roles:
            role_recommendation = "filter"
        else:
            role_recommendation = "reject"

        summaries.append(
            SignalSummary(
                signal_name=signal_name,
                best_period=best.period,
                best_regime=best.regime,
                max_events=best.total_events,
                avg_events=round(avg_events, 1),
                total_events_any=max(events_any, best.total_events),
                viable=viable,
                long_edge_bps=round(best.long_expectancy_bps, 4),
                short_edge_bps=round(best.short_expectancy_bps, 4),
                dominant_edge_bps=round(best.dominant_edge_bps, 4),
                quality_score=quality_score,
                dominant_side=dominant_side,
                signal_class=signal_class,
                edge_confidence=edge_confidence,
                sample_count_long=best.sample_count_long,
                sample_count_short=best.sample_count_short,
                tested_horizon_bars=best.tested_horizon_bars,
                profile_family=best.profile_family,
                min_required_total_events=int(profile["min_total_events"]),
                min_required_side_events=int(profile["min_side_events"]),
                allowed_roles=allowed_roles,
                role_recommendation=role_recommendation,
                quarantine=quarantine,
            )
        )

    return sorted(
        summaries,
        key=lambda s: (
            class_rank.get(s.signal_class, 0),
            s.quality_score,
            s.max_events,
        ),
        reverse=True,
    )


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
        "type": "signal_census_v3",
        "total_signals": len(SIGNAL_TRIGGERS),
        "total_tests": len(reports),
        "viable_count": sum(1 for s in summaries if s.viable),
        "core_count": sum(1 for s in summaries if s.signal_class == "core"),
        "speculative_count": sum(
            1 for s in summaries if s.signal_class == "speculative"
        ),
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
        "--output",
        type=str,
        default=None,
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
    output_dir = (
        Path(args.output)
        if args.output
        else ROOT / "analysis" / "pipeline_runs" / "latest"
    )
    save_screening(reports, summaries, output_dir)


if __name__ == "__main__":
    main()
