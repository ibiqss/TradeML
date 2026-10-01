# -*- coding: utf-8 -*-
"""Causal horizon refinement for the frozen 730-day SHORT impulse core.

This is not a new alpha search.  It checks whether the observed efficient
downside impulse is being capped by an arbitrary fixed exit horizon.  The
signal definition, regime partition, costs and symbols stay fixed while a
small pre-registered horizon grid is replayed through the common contract.
The report is research-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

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
HORIZONS = (12, 18, 24, 30, 36, 42, 48, 54, 60, 72, 84, 96, 120)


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


def _signal(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["range_position48"] <= 0.40)
        & (frame["return24"] <= 0.00)
        & (frame["close"] < frame["ema24"])
        & (frame["flow_delta"] <= -0.05)
        & (frame["rvol20"] >= 1.20)
        & (frame["compression_ratio96"] <= 1.00)
        & (frame["efficiency_96"] >= 0.08)
        & (frame["shock_ratio"] >= 1.00)
        & (frame["atr_rank_240"] <= 0.65)
        & (frame["peer_basket_return_24"] <= 0.0)
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_impulse_horizon_v1",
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
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    signals = {s: _signal(frame).fillna(False).astype(bool) for s, frame in frames.items()}
    for horizon in HORIZONS:
        spec = ExperimentSpec(
            experiment_id=f"short_70k_impulse_horizon_h{horizon}",
            candidate_id="SHORT_70K_IMPULSE_HORIZON_RESEARCH",
            candidate_version="short_70k_impulse_horizon_v1",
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
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": "downside_impulse_efficient08_breadth0",
            "horizon_bars": horizon,
            "selection": "fixed_signal_pre_registered_horizon_grid",
            "target_net_return_bps": 70000.0,
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return {
        "schema_version": "short_70k_impulse_horizon_refinement_v1",
        "report": "SHORT_70K_IMPULSE_HORIZON_REFINEMENT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "signal_definition": "frozen downside_impulse_efficient08_breadth0",
        "horizons": list(HORIZONS),
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_impulse_horizon_refinement_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: int(x["mechanism_research"]["horizon_bars"])):
        full = result.get("pooled", {}).get("full", {})
        print(result["mechanism_research"]["horizon_bars"], full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
