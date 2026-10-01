# -*- coding: utf-8 -*-
"""Research-only SHORT search using cumulative large-order flow divergence."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (24, 48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    regime: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _regime(frame: pd.DataFrame, name: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(name).fillna(False)


def _prep(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.copy()
        quote = pd.to_numeric(value["agg_trade_quote_volume"], errors="coerce").replace(0.0, np.nan)
        large10 = pd.to_numeric(value["agg_large_delta_quote_10k"], errors="coerce") / quote
        large50 = pd.to_numeric(value["agg_large_delta_quote_50k"], errors="coerce") / quote
        value["large_cvd10_6"] = large10.rolling(6, min_periods=3).sum()
        value["large_cvd10_24"] = large10.rolling(24, min_periods=12).sum()
        value["large_cvd50_6"] = large50.rolling(6, min_periods=3).sum()
        value["large_cvd50_24"] = large50.rolling(24, min_periods=12).sum()
        value["large_cvd10_24_change6"] = value["large_cvd10_24"].diff(6)
        value["large_cvd50_24_change6"] = value["large_cvd50_24"].diff(6)
        value["large_cvd10_z96"] = (value["large_cvd10_24"] - value["large_cvd10_24"].shift(1).rolling(96, min_periods=48).mean()) / value["large_cvd10_24"].shift(1).rolling(96, min_periods=48).std().replace(0.0, np.nan)
        value["large_cvd50_z96"] = (value["large_cvd50_24"] - value["large_cvd50_24"].shift(1).rolling(96, min_periods=48).mean()) / value["large_cvd50_24"].shift(1).rolling(96, min_periods=48).std().replace(0.0, np.nan)
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        out[symbol] = value
    return out


def _families() -> tuple[Hypothesis, ...]:
    return (
        Hypothesis("large_cvd_upper_distribution_short", "SIDEWAYS_LOWVOL", "A fresh upper-range high is rejected while normalized large-order CVD falls over six hours.", lambda f: _regime(f, "SIDEWAYS_LOWVOL") & (f["high"] > f["high48_prev"]) & (f["close"] < f["high48_prev"]) & (f["large_cvd50_24_change6"] <= -0.03) & (f["large_cvd50_24"] <= 0.0) & (f["close_location"] <= 0.45)),
        Hypothesis("large_cvd10_upper_distribution_short", "SIDEWAYS_LOWVOL", "A top sweep fails while the broader 10k large-order CVD remains negative.", lambda f: _regime(f, "SIDEWAYS_LOWVOL") & (f["high"] > f["high48_prev"]) & (f["close"] < f["high48_prev"]) & (f["large_cvd10_24_change6"] <= -0.05) & (f["large_cvd10_24"] <= 0.0) & (f["flow_delta"] <= 0.0) & (f["close_location"] <= 0.50)),
        Hypothesis("large_cvd_breakdown_acceptance_short", "SIDEWAYS_SHOCK", "A local floor breaks with persistent negative large-order CVD rather than a one-bar flow spike.", lambda f: _regime(f, "SIDEWAYS_SHOCK") & (f["close"] < f["low20_prev"]) & (f["close_location"] <= 0.40) & (f["large_cvd50_24"] <= -0.05) & (f["large_cvd50_24_change6"] <= 0.0) & (f["rvol20"] >= 1.0)),
        Hypothesis("large_cvd_trend_pullback_short", "HIGH_VOL_TREND", "A downtrend EMA retest rejects while large-order CVD fails to recover.", lambda f: _regime(f, "HIGH_VOL_TREND") & (f["ema24"] < f["ema96"]) & (f["high"] >= f["ema24"]) & (f["close"] < f["ema24"]) & (f["large_cvd10_24_change6"] <= 0.0) & (f["large_cvd10_24"] <= 0.0) & (f["flow_delta"] <= 0.0)),
        Hypothesis("large_cvd_buy_exhaustion_short", "SIDEWAYS_SHOCK", "Large buying CVD is already rolling over when price fails a local upper auction.", lambda f: _regime(f, "SIDEWAYS_SHOCK") & (f["high"] > f["high20_prev"]) & (f["close"] < f["high20_prev"]) & (f["large_cvd50_24_change6"] <= -0.03) & (f["large_cvd50_z96"] <= 0.0) & (f["close_location"] <= 0.45)),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_large_flow_cvd_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _prep(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_end = min(f.index.max() for f in frames.values()); scope_start = scope_end - pd.Timedelta(days=int(scope_days)); results: list[dict[str, Any]] = []; families = _families()
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "large_flow_cvd": "10k_50k_quote_normalized"} for s, f in frames.items()})
    for family in families:
        for horizon in HORIZONS:
            spec = ExperimentSpec(experiment_id=f"short_70k_large_flow_cvd_{family.name}_h{horizon}", candidate_id="SHORT_70K_LARGE_FLOW_CVD_RESEARCH", candidate_version="short_70k_large_flow_cvd_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=family.regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
            signals = {s: family.signal(f).fillna(False).astype(bool) for s, f in frames.items()}; result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": family.name, "regime": family.regime, "description": family.description, "horizon_bars": horizon, "selection": "pre_registered_large_order_cvd_divergence_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}; results.append(result)
    return {"schema_version": "short_70k_large_flow_cvd_search_v1", "report": "SHORT_70K_LARGE_FLOW_CVD_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "large_flow_cvd_asof": "closed signal candle", "no_promotion": True}, "families": [{"name": f.name, "regime": f.regime, "description": f.description} for f in families], "results": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_large_flow_cvd_search_1h_730d_20260830.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | experiments={len(report['results'])}");
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {}); mr = result.get("mechanism_research", {}); print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__": main()
