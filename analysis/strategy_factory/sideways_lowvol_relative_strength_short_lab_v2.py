# -*- coding: utf-8 -*-
"""Causal relative-strength SHORT variants for SIDEWAYS_LOWVOL.

The original relative-strength fade was too broad and often entered after
the market had already turned down.  These are four fixed variants requiring
an upper-range location and a still-firm peer basket before fading the leader.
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


REGIME = "SIDEWAYS_LOWVOL"
REPORT_VERSION = "sideways_lowvol_relative_strength_short_lab_v2"


def _hypotheses() -> list[Hypothesis]:
    def leader_fade_peer_firm(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["relative_strength_24"] >= 0.006)
            & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
            & (frame["peer_basket_return_24"] >= 0.0)
            & (frame["close"] > frame["ema12"])
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_delta"] <= 0.0)
            & (frame["close_location"] <= 0.50)
        )

    def leader_exhaustion_upper(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["relative_strength_24"] >= 0.003)
            & ((frame["relative_strength_24"] - frame["relative_strength_24"].shift(1)) <= -0.003)
            & (frame["peer_basket_return_24"] >= 0.0)
            & (frame["close"] >= frame["ema24"])
            & (frame["high"] > frame["high48_prev"])
            & (frame["close_location"] <= 0.50)
            & (frame["flow_delta"] <= 0.0)
        )

    def spread_reversal(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["relative_strength_24"] >= 0.010)
            & ((frame["relative_strength_24"] - frame["relative_strength_24"].shift(1)) <= -0.004)
            & (frame["peer_basket_return_24"] > 0.0)
            & (frame["close"] > frame["ema12"])
            & (frame["flow_delta"] <= 0.0)
            & (frame["close_location"] <= 0.55)
        )

    def leader_buy_absorption(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["relative_strength_24"] >= 0.006)
            & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
            & (frame["peer_basket_return_24"] >= 0.0)
            & (frame["agg_large_buy_quote_50k"] > frame["large_buy_p95_240"])
            & (frame["large_delta_ratio_50k"] >= 0.02)
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["flow_delta"] < frame["flow_delta"].shift(1))
            & (frame["close_location"] <= 0.50)
        )

    return [
        Hypothesis("leader_fade_peer_firm_short_v2", "SHORT", REGIME, "A relative leader loses strength while peers remain firm and the upper-range auction fails.", {"relative_strength_min": 0.006, "peer_return_min": 0.0}, leader_fade_peer_firm),
        Hypothesis("leader_exhaustion_upper_short_v2", "SHORT", REGIME, "A sharp relative-strength reversal rejects the upper range while price remains above EMA24.", {"relative_strength_min": 0.003, "relative_strength_drop": -0.003}, leader_exhaustion_upper),
        Hypothesis("relative_strength_spread_reversal_short_v2", "SHORT", REGIME, "An extreme relative spread reverses against a firm peer basket before the leader loses EMA12.", {"relative_strength_min": 0.010, "relative_strength_drop": -0.004}, spread_reversal),
        Hypothesis("leader_buy_absorption_short_v2", "SHORT", REGIME, "A relative leader's aggressive buying is absorbed at the upper boundary while peers remain firm.", {"relative_strength_min": 0.006, "large_buy_quantile": 0.95}, leader_buy_absorption),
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
    return {"schema_version": REPORT_VERSION, "report": "SIDEWAYS_LOWVOL_RELATIVE_STRENGTH_SHORT_LAB_V2", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "recent_days": 120, "holdout_days": max(1, int(round(scope_days * 0.30))), "regime": REGIME}, "lineage": {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")} for symbol in symbols}, "search_policy": {"selection": "diagnostic_only", "exit_grid": [item.to_dict() for item in _exit_grid()], "no_promotion": True, "no_shadow": True}, "results": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_relative_strength_short_lab_v2_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(symbols=tuple(str(item).upper() for item in args.symbols), scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
