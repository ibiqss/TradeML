# -*- coding: utf-8 -*-
"""Bounded cross-asset SHORT mechanism search.

The existing low-vol impulse uses only the peer median.  This lab adds a
small, pre-registered cross-sectional state layer (synchronized downside,
leader failure and breadth deterioration) and evaluates it under the same
closed-candle/next-open contract.  It is research-only.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZONS = (48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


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


def _add_cross_asset(frames: dict[str, pd.DataFrame]) -> None:
    returns = pd.DataFrame({symbol: frame["close"].pct_change(24) for symbol, frame in frames.items()})
    basket = returns.median(axis=1, skipna=True)
    breadth_down = (returns < 0.0).sum(axis=1)
    breadth_up = (returns > 0.0).sum(axis=1)
    for symbol, frame in frames.items():
        own = returns[symbol].reindex(frame.index)
        frame["cross_breadth_down"] = breadth_down.reindex(frame.index)
        frame["cross_breadth_up"] = breadth_up.reindex(frame.index)
        frame["cross_breadth_down_change"] = frame["cross_breadth_down"].diff(6)
        frame["cross_breadth_up_change"] = frame["cross_breadth_up"].diff(6)
        frame["cross_basket_return"] = basket.reindex(frame.index)
        frame["cross_basket_slope"] = frame["cross_basket_return"].diff(6)
        frame["cross_relative_strength"] = own - frame["cross_basket_return"]
        frame["cross_relative_slope"] = frame["cross_relative_strength"].diff(6)


def _families() -> tuple[Hypothesis, ...]:
    def impulse(f: pd.DataFrame) -> pd.Series:
        return (
            (f["range_position48"] <= 0.40)
            & (f["return24"] <= 0.00)
            & (f["close"] < f["ema24"])
            & (f["flow_delta"] <= -0.05)
            & (f["rvol20"] >= 1.20)
            & (f["compression_ratio96"] <= 1.00)
            & (f["efficiency_96"] >= 0.08)
            & (f["shock_ratio"] >= 1.00)
            & (f["atr_rank_240"] <= 0.65)
            & (f["peer_basket_return_24"] <= 0.0)
        )

    def synchronized(f: pd.DataFrame) -> pd.Series:
        return impulse(f) & (f["cross_breadth_down"] >= 2) & (f["cross_basket_slope"] < 0.0)

    def all_down(f: pd.DataFrame) -> pd.Series:
        return impulse(f) & (f["cross_breadth_down"] >= 3)

    def leader_failure(f: pd.DataFrame) -> pd.Series:
        return impulse(f) & (f["cross_relative_strength"] >= 0.005) & (f["cross_relative_slope"] < 0.0)

    def laggard_failure(f: pd.DataFrame) -> pd.Series:
        return impulse(f) & (f["cross_relative_strength"] <= -0.005) & (f["cross_relative_slope"] < 0.0)

    def breadth_flip(f: pd.DataFrame) -> pd.Series:
        return (
            (f["cross_breadth_down"] >= 2)
            & (f["cross_breadth_down_change"] > 0.0)
            & (f["cross_basket_slope"] < 0.0)
            & (f["close"] < f["ema24"])
            & (f["flow_delta"] <= -0.02)
            & (f["close_location"] <= 0.45)
            & (f["rvol20"] >= 1.0)
        )

    def leader_break(f: pd.DataFrame) -> pd.Series:
        return (
            (f["cross_relative_strength"] >= 0.005)
            & (f["cross_relative_slope"] < -0.002)
            & (f["cross_basket_return"] <= 0.0)
            & (f["close"] < f["ema12"])
            & (f["flow_delta"] <= -0.02)
            & (f["close_location"] <= 0.45)
        )

    def synchronized_break(f: pd.DataFrame) -> pd.Series:
        return (
            (f["cross_breadth_down"] >= 2)
            & (f["cross_basket_return"] <= -0.005)
            & (f["cross_basket_slope"] < 0.0)
            & (f["close"] < f["low48_prev"])
            & (f["close_location"] <= 0.40)
            & (f["flow_delta"] <= -0.02)
            & (f["rvol20"] >= 1.0)
        )

    return (
        Hypothesis("impulse_synchronized_downside", "Frozen impulse plus at least two coins down and worsening basket slope.", synchronized),
        Hypothesis("impulse_all_three_down", "Frozen impulse while all three primary coins have negative 24h returns.", all_down),
        Hypothesis("impulse_leader_failure", "A relative leader loses strength while the peer basket is weak.", leader_failure),
        Hypothesis("impulse_laggard_failure", "A relative laggard continues losing strength with the basket.", laggard_failure),
        Hypothesis("breadth_flip_short", "Downside breadth expands into a weakening basket with negative flow.", breadth_flip),
        Hypothesis("leader_break_short", "Leader-to-basket relative strength breaks down below EMA12.", leader_break),
        Hypothesis("synchronized_break_short", "Synchronized basket weakness accepts a fresh 48h downside break.", synchronized_break),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_cross_asset_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, scope_end = _scope(frames, scope_days)
    _add_cross_asset(frames)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "cross_asset": "BTC_ETH_SOL_24h_returns"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_cross_asset_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_CROSS_ASSET_RESEARCH",
                candidate_version="short_70k_cross_asset_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": family.name, "description": family.description, "regime": REGIME, "horizon_bars": horizon, "selection": "pre_registered_cross_asset_state_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {
        "schema_version": "short_70k_cross_asset_search_v1",
        "report": "SHORT_70K_CROSS_ASSET_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "cross_asset_asof": "closed signal candle", "no_promotion": True},
        "families": [{"name": f.name, "description": f.description} for f in _families()],
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_cross_asset_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float((x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18)), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
