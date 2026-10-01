# -*- coding: utf-8 -*-
"""Second, pre-registered SIDEWAYS_LOWVOL SHORT mechanism sweep.

These families are deliberately different from the first pass: they model a
bull trap or exhaustion event rather than a generic upper-range reversion.
The lab is diagnostic-only and never creates a candidate or shadow bundle.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import (
    Hypothesis,
    _coarse_one,
    _exit_grid,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import save_report


REPORT_VERSION = "sideways_lowvol_short_mechanism_lab_v2"
REGIME = "SIDEWAYS_LOWVOL"
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")


def _hypotheses() -> list[Hypothesis]:
    def bull_trap(frame: pd.DataFrame) -> pd.Series:
        accepted_above = (
            (frame["close"].shift(1) > frame["high48_prev"].shift(1))
            & (frame["close"].shift(1) > frame["open"].shift(1))
        )
        return (
            accepted_above
            & (frame["close"] < frame["high48_prev"])
            & (frame["close"] < frame["close"].shift(1))
            & (frame["flow_delta"] <= -0.01)
            & (frame["close_location"] <= 0.45)
        )

    def wick_climax_flow_flip(frame: pd.DataFrame) -> pd.Series:
        candle_range = frame["range"].replace(0.0, pd.NA)
        upper_wick = (frame["high"] - frame[["open", "close"]].max(axis=1)) / candle_range
        return (
            (frame["high"] > frame["high48_prev"])
            & (upper_wick >= 0.45)
            & (frame["rvol20"] >= 1.00)
            & (frame["flow_delta"].shift(1) >= 0.02)
            & (frame["flow_delta"] <= -0.02)
            & (frame["close_location"] <= 0.45)
        )

    def z_rejection(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["z48"] >= 1.35)
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_z48"] <= -0.25)
            & (frame["close_location"] <= 0.45)
            & (frame["rvol20"] >= 0.90)
        )

    def climax_no_followthrough(frame: pd.DataFrame) -> pd.Series:
        prior_range_ratio = (frame["range"].shift(1) / frame["range20_mean"].shift(1))
        prior_climax = (
            (frame["high"].shift(1) > frame["high48_prev"].shift(1))
            & (prior_range_ratio >= 1.35)
            & (frame["rvol20"].shift(1) >= 1.10)
            & (frame["close_location"].shift(1) >= 0.60)
        )
        return (
            prior_climax
            & (frame["high"] <= frame["high"].shift(1))
            & (frame["close"] < frame["close"].shift(1))
            & (frame["flow_delta"] <= -0.01)
            & (frame["close_location"] <= 0.50)
        )

    def upper_retest_fail(frame: pd.DataFrame) -> pd.Series:
        break_bar = (
            (frame["close"].shift(1) > frame["high48_prev"].shift(1))
            & (frame["rvol20"].shift(1) >= 0.90)
        )
        return (
            break_bar
            & (frame["high"] >= frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_delta"] < 0.0)
            & (frame["close_location"] <= 0.50)
        )

    return [
        Hypothesis(
            "upper_breakout_bull_trap_short_v2",
            "SHORT",
            REGIME,
            "A prior upper-range acceptance fails on the next closed candle; short only after the bull trap is visible.",
            {"acceptance_window": 1.0, "flow_delta_max": -0.01, "close_location_max": 0.45},
            bull_trap,
        ),
        Hypothesis(
            "upper_wick_climax_flow_flip_short_v2",
            "SHORT",
            REGIME,
            "Upper wick climax with aggressive-buy to aggressive-sell flow flip and weak close.",
            {"upper_wick_min": 0.45, "rvol_min": 1.0, "flow_flip": 0.02},
            wick_climax_flow_flip,
        ),
        Hypothesis(
            "upper_z_rejection_flow_short_v2",
            "SHORT",
            REGIME,
            "Statistically stretched upper range rejects with negative standardized flow.",
            {"z48_min": 1.35, "flow_z_max": -0.25, "rvol_min": 0.90},
            z_rejection,
        ),
        Hypothesis(
            "volume_climax_no_followthrough_short_v2",
            "SHORT",
            REGIME,
            "High-volume upper climax receives no next-bar follow-through and then closes lower.",
            {"prior_range_ratio_min": 1.35, "prior_rvol_min": 1.10, "flow_delta_max": -0.01},
            climax_no_followthrough,
        ),
        Hypothesis(
            "upper_breakout_retest_failure_short_v2",
            "SHORT",
            REGIME,
            "An accepted breakout retests the upper boundary but cannot hold it, with negative flow confirmation.",
            {"breakout_rvol_min": 0.90, "flow_delta_max": 0.0, "close_location_max": 0.50},
            upper_retest_fail,
        ),
    ]


def run_lab(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    scope_days: int = 730,
    data_dir: str = "data/historical",
    micro_dir: str = "data/microstructure",
    context_dir: str = "data/futures_context",
) -> dict:
    frames = _load_frames(symbols, data_dir, micro_dir, context_dir, allow_derived_oi=False)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table
    hypotheses = _hypotheses()
    results: list[dict] = []
    for hypothesis in hypotheses:
        for exit_spec in _exit_grid():
            row = _coarse_one(
                hypothesis,
                exit_spec,
                frames,
                scope_start,
                holdout_days=max(1, int(round(scope_days * 0.30))),
            )
            row.pop("trades", None)
            results.append(row)
    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_SHORT_MECHANISM_LAB_V2",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": REGIME,
        },
        "lineage": {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")} for symbol in symbols},
        "search_policy": {
            "selection": "diagnostic_only",
            "mechanisms": [item.family for item in hypotheses],
            "exit_grid": [item.to_dict() for item in _exit_grid()],
            "no_promotion": True,
            "no_shadow": True,
        },
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_mechanism_lab_v2_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(symbols=tuple(str(item).upper() for item in args.symbols), scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
