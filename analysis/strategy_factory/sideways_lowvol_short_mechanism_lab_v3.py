# -*- coding: utf-8 -*-
"""Third SIDEWAYS_LOWVOL SHORT pass: explicit flat-regime gating.

Earlier attempts were often caught in directional continuation despite the
coarse regime label.  These mechanisms require low directional efficiency,
moderate ATR rank and bounded 24h drift before taking an upper rejection.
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
from analysis.strategy_factory.regime_mechanism_search import Hypothesis, _coarse_one, _exit_grid, _load_frames
from analysis.strategy_factory.research_experiment import save_report


REPORT_VERSION = "sideways_lowvol_short_mechanism_lab_v3"
REGIME = "SIDEWAYS_LOWVOL"
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")


def _flat_gate(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["efficiency_96"] <= 0.15)
        & (frame["atr_rank_240"] <= 0.60)
        & (frame["return24"].abs() <= 0.025)
    )


def _hypotheses() -> list[Hypothesis]:
    def flat_upper_rejection(frame: pd.DataFrame) -> pd.Series:
        return (
            _flat_gate(frame)
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_delta"] >= 0.02)
            & (frame["close_location"] <= 0.45)
        )

    def flat_buy_absorption(frame: pd.DataFrame) -> pd.Series:
        return (
            _flat_gate(frame)
            & (frame["agg_large_buy_quote_50k"] > frame["large_buy_p95_240"])
            & (frame["large_delta_ratio_50k"] >= 0.02)
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_delta"] < frame["flow_delta"].shift(1))
            & (frame["close_location"] <= 0.50)
        )

    def flat_z_reversion(frame: pd.DataFrame) -> pd.Series:
        return (
            _flat_gate(frame)
            & (frame["z48"] >= 1.25)
            & (frame["close"] < frame["close"].shift(1))
            & (frame["flow_delta"] <= 0.0)
            & (frame["close_location"] <= 0.50)
        )

    def flat_upper_flow_flip(frame: pd.DataFrame) -> pd.Series:
        return (
            _flat_gate(frame)
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_delta"].shift(1) >= 0.01)
            & (frame["flow_delta"] <= -0.01)
            & (frame["close"] < frame["close"].shift(1))
            & (frame["close_location"] <= 0.50)
        )

    return [
        Hypothesis(
            "flat_upper_rejection_short_v3",
            "SHORT",
            REGIME,
            "Upper failed auction only inside a flat, low-efficiency regime, with buying effort but weak close.",
            {"efficiency_max": 0.15, "atr_rank_max": 0.60, "abs_return24_max": 0.025, "flow_min": 0.02},
            flat_upper_rejection,
        ),
        Hypothesis(
            "flat_buy_absorption_short_v3",
            "SHORT",
            REGIME,
            "Large aggressive buying is absorbed at the upper boundary while the regime remains flat.",
            {"efficiency_max": 0.15, "atr_rank_max": 0.60, "large_buy_quantile": 0.95},
            flat_buy_absorption,
        ),
        Hypothesis(
            "flat_z_reversion_short_v3",
            "SHORT",
            REGIME,
            "Upper statistical deviation mean-reverts only when directional efficiency and drift remain bounded.",
            {"efficiency_max": 0.15, "atr_rank_max": 0.60, "z48_min": 1.25},
            flat_z_reversion,
        ),
        Hypothesis(
            "flat_upper_flow_flip_short_v3",
            "SHORT",
            REGIME,
            "At a flat upper boundary, positive flow flips negative before a lower close.",
            {"efficiency_max": 0.15, "atr_rank_max": 0.60, "flow_flip": 0.01},
            flat_upper_flow_flip,
        ),
    ]


def run_lab(*, symbols: tuple[str, ...] = DEFAULT_SYMBOLS, scope_days: int = 730) -> dict:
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
        "report": "SIDEWAYS_LOWVOL_SHORT_MECHANISM_LAB_V3",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "recent_days": 120, "holdout_days": max(1, int(round(scope_days * 0.30))), "regime": REGIME},
        "lineage": {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")} for symbol in symbols},
        "search_policy": {"selection": "diagnostic_only", "flat_gate": {"efficiency_max": 0.15, "atr_rank_max": 0.60, "abs_return24_max": 0.025}, "exit_grid": [item.to_dict() for item in _exit_grid()], "no_promotion": True, "no_shadow": True},
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_mechanism_lab_v3_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(symbols=tuple(str(item).upper() for item in args.symbols), scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
