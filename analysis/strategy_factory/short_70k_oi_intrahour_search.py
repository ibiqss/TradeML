# -*- coding: utf-8 -*-
"""Bounded SHORT search using intrahour 5M open-interest path features.

The standard 1H context keeps only the last OI observation in each hour.  This
research-only lab preserves the causal 5M path instead: first-to-last change,
the maximum intrahour OI drawdown and the rebound from that drawdown.  A
downside impulse accompanied by real intrahour deleveraging or fresh short
building is tested as an orthogonal context, without changing the frozen
price/flow impulse definition.
"""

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
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZONS = (24, 48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _join_oi_path(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    root = Path("data/futures_context")
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        path = root / f"{symbol}USDT_metrics_5m.parquet"
        metrics = pd.read_parquet(path)
        ts = "create_time" if "create_time" in metrics.columns else "timestamp"
        metrics[ts] = pd.to_datetime(metrics[ts], utc=True)
        metrics = metrics.set_index(ts).sort_index()
        oi_col = "sum_open_interest" if "sum_open_interest" in metrics.columns else "open_interest"
        oi = pd.to_numeric(metrics[oi_col], errors="coerce")
        hourly = pd.DataFrame({"oi_first": oi.resample("1h").first(), "oi_last": oi.resample("1h").last(), "oi_min": oi.resample("1h").min(), "oi_max": oi.resample("1h").max()})
        hourly["oi_intrahour_change"] = hourly["oi_last"] / hourly["oi_first"].replace(0.0, np.nan) - 1.0
        hourly["oi_intrahour_drop"] = hourly["oi_min"] / hourly["oi_first"].replace(0.0, np.nan) - 1.0
        hourly["oi_intrahour_rise"] = hourly["oi_max"] / hourly["oi_first"].replace(0.0, np.nan) - 1.0
        hourly["oi_intrahour_rebound"] = hourly["oi_last"] / hourly["oi_min"].replace(0.0, np.nan) - 1.0
        value = frame.join(hourly, how="left")
        value["oi_intrahour_ready"] = value[["oi_intrahour_drop", "oi_intrahour_rebound"]].notna().all(axis=1)
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["intrahour_oi_source"] = str(path)
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        out[symbol] = value
    return out


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _impulse(f: pd.DataFrame) -> pd.Series:
    return ((f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.05) & (f["rvol20"] >= 1.20) & (f["compression_ratio96"] <= 1.0) & (f["efficiency_96"] >= 0.08) & (f["shock_ratio"] >= 1.0) & (f["atr_rank_240"] <= 0.65) & (f["peer_basket_return_24"] <= 0.0) & f["oi_intrahour_ready"])


def _families() -> tuple[Hypothesis, ...]:
    return (
        Hypothesis("impulse_oi_drop", "Impulse with at least 0.5% intrahour OI drawdown.", lambda f: _impulse(f) & (f["oi_intrahour_drop"] <= -0.005)),
        Hypothesis("impulse_oi_capitulation", "Impulse with at least 1% intrahour OI drawdown.", lambda f: _impulse(f) & (f["oi_intrahour_drop"] <= -0.01)),
        Hypothesis("impulse_oi_rebound", "Intrahour OI first drops then rebounds at least 0.5% by the close.", lambda f: _impulse(f) & (f["oi_intrahour_drop"] <= -0.005) & (f["oi_intrahour_rebound"] >= 0.005)),
        Hypothesis("impulse_oi_drop_close", "OI drawdown finishes lower, consistent with deleveraging rather than a transient tick.", lambda f: _impulse(f) & (f["oi_intrahour_drop"] <= -0.005) & (f["oi_intrahour_change"] <= -0.0025)),
        Hypothesis("impulse_oi_rise", "Impulse with at least 0.5% intrahour OI expansion.", lambda f: _impulse(f) & (f["oi_intrahour_rise"] >= 0.005)),
        Hypothesis("impulse_oi_build_close", "OI expands intrahour and finishes at least 0.25% above its first observation.", lambda f: _impulse(f) & (f["oi_intrahour_change"] >= 0.0025)),
        Hypothesis("impulse_oi_range", "Impulse with a wide intrahour OI range (at least 1%).", lambda f: _impulse(f) & ((f["oi_intrahour_rise"] - f["oi_intrahour_drop"]) >= 0.01)),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_oi_intrahour_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "oi_intrahour"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _join_oi_path(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat(), "intrahour_oi_source": f.attrs.get("intrahour_oi_source")} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "intrahour_oi_source": f.attrs.get("intrahour_oi_source")} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(experiment_id=f"short_70k_oi_intrahour_{family.name}_h{horizon}", candidate_id="SHORT_70K_OI_INTRAHOUR_RESEARCH", candidate_version="short_70k_oi_intrahour_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
            signals = {s: family.signal(frame).fillna(False).astype(bool) for s, frame in frames.items()}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": family.name, "description": family.description, "regime": REGIME, "horizon_bars": horizon, "selection": "pre_registered_intrahour_oi_path_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": "short_70k_oi_intrahour_search_v1", "report": "SHORT_70K_OI_INTRAHOUR_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "oi_asof": "last closed 5m in signal hour plus intrahour extrema", "no_promotion": True}, "context_lineage": {"source_dir": "data/futures_context", "features": ["oi_intrahour_change", "oi_intrahour_drop", "oi_intrahour_rise", "oi_intrahour_rebound"]}, "families": [{"name": f.name, "description": f.description} for f in _families()], "results": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_oi_intrahour_search_1h_730d_20260830.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True)[:25]:
        full = result.get("pooled", {}).get("full", {}); mr = result.get("mechanism_research", {}); print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
