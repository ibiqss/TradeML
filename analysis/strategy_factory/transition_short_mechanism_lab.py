# -*- coding: utf-8 -*-
"""Research-only SHORT mechanism sweep for the TRANSITION regime."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import Hypothesis, _coarse_one, _exit_grid, _load_frames
from analysis.strategy_factory.research_experiment import save_report


REGIME = "TRANSITION"
REPORT_VERSION = "transition_short_mechanism_lab_v1"


def _hypotheses() -> list[Hypothesis]:
    def pullback_failure(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["ema24"] < frame["ema96"])
            & (frame["high"] >= frame["ema24"])
            & (frame["close"] < frame["ema24"])
            & (frame["flow_delta"] <= 0.0)
            & (frame["close_location"] <= 0.45)
            & (frame["rvol20"] >= 0.80)
        )

    def breakdown_retest(frame: pd.DataFrame) -> pd.Series:
        breakdown = (frame["close"].shift(1) < frame["low48_prev"].shift(1))
        return (
            breakdown
            & (frame["high"] >= frame["low48_prev"])
            & (frame["close"] < frame["low48_prev"])
            & (frame["flow_delta"] <= -0.01)
            & (frame["close_location"] <= 0.45)
        )

    def relief_rally_failure(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["ema24"] < frame["ema96"])
            & (frame["return24"] >= 0.015)
            & (frame["close"] < frame["ema24"])
            & (frame["flow_delta"] <= 0.0)
            & (frame["relative_strength_24"] <= 0.0)
        )

    def lower_low_flow_acceptance(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["shock_ratio"] >= 1.15)
            & (frame["close"] < frame["low20_prev"])
            & (frame["taker_buy_ratio"] <= 0.48)
            & (frame["flow_delta"] <= -0.02)
            & (frame["close_location"] <= 0.40)
        )

    return [
        Hypothesis("transition_pullback_failure_short", "SHORT", REGIME, "Downtrend pullback into EMA24 fails on negative flow.", {"flow_max": 0.0, "close_location_max": 0.45}, pullback_failure),
        Hypothesis("transition_breakdown_retest_short", "SHORT", REGIME, "A lower-range breakdown retests the boundary from below and rejects.", {"flow_max": -0.01, "close_location_max": 0.45}, breakdown_retest),
        Hypothesis("transition_relief_rally_failure_short", "SHORT", REGIME, "A countertrend relief rally fails below EMA24 while relative strength remains weak.", {"return24_min": 0.015, "flow_max": 0.0}, relief_rally_failure),
        Hypothesis("transition_lower_low_acceptance_short", "SHORT", REGIME, "Volatility expansion accepts a lower low with aggressive sell flow.", {"shock_ratio_min": 1.15, "flow_max": -0.02}, lower_low_flow_acceptance),
    ]


def run_lab(*, symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"), scope_days: int = 730) -> dict:
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=False)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table
    results = []
    for hypothesis in _hypotheses():
        for exit_spec in _exit_grid():
            row = _coarse_one(hypothesis, exit_spec, frames, scope_start, holdout_days=max(1, int(round(scope_days * 0.30))))
            row.pop("trades", None)
            results.append(row)
    return {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_SHORT_MECHANISM_LAB",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "recent_days": 120, "holdout_days": max(1, int(round(scope_days * 0.30))), "regime": REGIME},
        "lineage": {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")} for symbol in symbols},
        "search_policy": {"selection": "diagnostic_only", "exit_grid": [item.to_dict() for item in _exit_grid()], "no_promotion": True, "no_shadow": True},
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_short_mechanism_lab_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(symbols=tuple(str(item).upper() for item in args.symbols), scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
