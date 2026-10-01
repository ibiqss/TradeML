# -*- coding: utf-8 -*-
"""Research-only SHORT search for price/CVD divergence and flow rollover."""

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


def _add_cvd(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.copy()
        delta = pd.to_numeric(value["delta_volume"], errors="coerce")
        value["cvd24"] = delta.rolling(24, min_periods=12).sum()
        value["cvd48"] = delta.rolling(48, min_periods=24).sum()
        value["cvd24_change6"] = value["cvd24"].diff(6)
        value["cvd24_slope"] = value["cvd24"].diff(6) / delta.abs().rolling(24, min_periods=12).sum().replace(0.0, np.nan)
        value["price24"] = value["close"].pct_change(24)
        value["price6"] = value["close"].pct_change(6)
        value["cvd_divergence"] = value["price24"] - value["cvd24_slope"]
        # CVD's units differ by coin; compare its causal normalized slope.
        value["cvd_z96"] = (value["cvd24"] - value["cvd24"].shift(1).rolling(96, min_periods=48).mean()) / value["cvd24"].shift(1).rolling(96, min_periods=48).std().replace(0.0, np.nan)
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
        Hypothesis(
            "upper_price_cvd_divergence_short",
            "SIDEWAYS_LOWVOL",
            "Price takes a fresh 48h high while normalized CVD rolls over, then the closed candle fails back below the ceiling.",
            lambda f: (
                _regime(f, "SIDEWAYS_LOWVOL")
                & (f["high"] > f["high48_prev"])
                & (f["close"] < f["high48_prev"])
                & (f["price24"] >= 0.01)
                & (f["cvd24_slope"] <= -0.10)
                & (f["cvd24_change6"] < 0.0)
                & (f["close_location"] <= 0.45)
                & (f["rvol20"] >= 0.90)
            ),
        ),
        Hypothesis(
            "cvd_rollover_below_ema_short",
            "SIDEWAYS_LOWVOL",
            "Positive price extension loses CVD support and closes below EMA24 with negative current flow.",
            lambda f: (
                _regime(f, "SIDEWAYS_LOWVOL")
                & (f["price24"] >= 0.015)
                & (f["cvd24_slope"] <= -0.10)
                & (f["cvd_z96"] <= -0.5)
                & (f["close"] < f["ema24"])
                & (f["flow_delta"] <= -0.01)
                & (f["close_location"] <= 0.50)
            ),
        ),
        Hypothesis(
            "breakdown_cvd_confirmation_short",
            "SIDEWAYS_SHOCK",
            "A shock breaks the local floor while CVD confirms persistent aggressive selling rather than a transient wick.",
            lambda f: (
                _regime(f, "SIDEWAYS_SHOCK")
                & (f["close"] < f["low20_prev"])
                & (f["close_location"] <= 0.40)
                & (f["shock_ratio"] >= 1.0)
                & (f["cvd24_slope"] <= -0.15)
                & (f["cvd24"] < 0.0)
                & (f["rvol20"] >= 1.0)
            ),
        ),
        Hypothesis(
            "price_cvd_lower_high_short",
            "HIGH_VOL_TREND",
            "Downtrend pullback makes a lower price high while CVD fails to recover and closes back below EMA24.",
            lambda f: (
                _regime(f, "HIGH_VOL_TREND")
                & (f["ema24"] < f["ema96"])
                & (f["high"] >= f["ema24"])
                & (f["close"] < f["ema24"])
                & (f["cvd24_change6"] <= 0.0)
                & (f["cvd24_slope"] <= -0.05)
                & (f["flow_delta"] <= 0.0)
                & (f["close_location"] <= 0.45)
            ),
        ),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_cvd_divergence_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _add_cvd(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_end = min(f.index.max() for f in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    results: list[dict[str, Any]] = []
    families = _families()
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "cvd_source": "canonical_delta_volume"} for s, f in frames.items()})
    for family in families:
        for horizon in HORIZONS:
            spec = ExperimentSpec(experiment_id=f"short_70k_cvd_{family.name}_h{horizon}", candidate_id="SHORT_70K_CVD_DIVERGENCE_RESEARCH", candidate_version="short_70k_cvd_divergence_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=family.regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
            signals = {s: family.signal(f).fillna(False).astype(bool) for s, f in frames.items()}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": family.name, "regime": family.regime, "description": family.description, "horizon_bars": horizon, "selection": "pre_registered_price_cvd_divergence_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": "short_70k_cvd_divergence_search_v1", "report": "SHORT_70K_CVD_DIVERGENCE_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "cvd_asof": "closed signal candle", "no_promotion": True}, "families": [{"name": f.name, "regime": f.regime, "description": f.description} for f in families], "results": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_cvd_divergence_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
