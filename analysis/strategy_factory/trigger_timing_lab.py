# -*- coding: utf-8 -*-
"""Pre-registered causal timing study for 1h continuation triggers.

The study compares a small set of mechanism-defined trigger states over fixed
holding horizons. Future-shifted signals are controls only and are never used
as executable entries or selected as a strategy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.alpha_mechanism_lab import (
    _continuation,
    _pullback_anticipation,
    _score_report,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window
from analysis.strategy_factory.trend_continuation_context_lab import _pullback_reclaim_signals


TIMING_HORIZONS = (4, 8, 12, 16, 24)
TIMING_VARIANTS: tuple[tuple[str, Callable], ...] = (
    ("continuation_acceptance", _continuation),
    ("pullback_anticipation", _pullback_anticipation),
    ("pullback_reclaim", _pullback_reclaim_signals),
)


def run_lab(
    *,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    random_runs: int = 200,
    monte_carlo_runs: int = 100,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> dict[str, Any]:
    raw_frames = build_cross_asset_frames(
        symbols,
        timeframe="1h",
        data_dir=data_dir,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )
    frames, date_window = resolve_research_window(
        raw_frames,
        start=start,
        end=end,
        lookback_days=lookback_days,
    )
    reports: list[dict[str, Any]] = []
    for variant_id, builder in TIMING_VARIANTS:
        for symbol, frame in frames.items():
            long_signal, short_signal = builder(frame)
            for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                for horizon in TIMING_HORIZONS:
                    result = _score_report(
                        frame,
                        signal,
                        side=side,
                        timeframe="1h",
                        horizon=horizon,
                        random_runs=random_runs,
                        monte_carlo_runs=monte_carlo_runs,
                    )
                    reports.append({
                        "variant": variant_id,
                        "symbol": symbol,
                        "side": side,
                        "horizon_bars": horizon,
                        **result,
                    })
    return {
        "schema_version": "trigger_timing_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "timeframe": "1h",
        "symbols": list(frames),
        "date_window": date_window,
        "timing_horizons_bars": list(TIMING_HORIZONS),
        "variants": [item[0] for item in TIMING_VARIANTS],
        "search_policy": "pre_registered_causal_timing_comparison_no_future_shift_selection",
        "future_shift_policy": "diagnostic_controls_only_not_executable",
        "reports": reports,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--random-runs", type=int, default=200)
    parser.add_argument("--monte-carlo-runs", type=int, default=100)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true", help="explicit diagnostic mode; never use for primary selection")
    parser.add_argument("--save", default="analysis/reports/trigger_timing_lab_1h_730d_v1.json")
    args = parser.parse_args()
    report = run_lab(
        symbols=tuple(str(item).upper() for item in args.symbols),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        random_runs=args.random_runs,
        monte_carlo_runs=args.monte_carlo_runs,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "reports": len(report["reports"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
