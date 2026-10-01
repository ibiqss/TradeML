# -*- coding: utf-8 -*-
"""Pre-registered high-volatility downside-continuation SHORT research.

The SIDEWAYS_LOWVOL router is the current ceiling.  This lab tests a distinct
mechanism instead of tightening that router again: an accepted downside break
or a pullback rejection while volatility is already elevated.  All rules are
declared before replay, use only the closed signal candle, and are evaluated
with the canonical next-open/fixed-horizon contract.  Research-only.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_router_feature_filter_search import _profile, _scope  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (24, 48, 72, 96)
SCOPE_DAYS = 730


def _range_expansion(frame: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(frame["range"], errors="coerce") / pd.to_numeric(frame["range20_mean"], errors="coerce").replace(0, pd.NA)


def _mechanisms(frame: pd.DataFrame) -> dict[str, pd.Series]:
    expansion = _range_expansion(frame)
    highvol = pd.to_numeric(frame["atr_rank_240"], errors="coerce") >= 0.75
    downtrend = (frame["ema24"] < frame["ema96"]) & (frame["close"] < frame["ema24"])
    flow = pd.to_numeric(frame["flow_delta"], errors="coerce")
    large_flow = pd.to_numeric(frame["large_delta_ratio_50k"], errors="coerce")
    return {
        "accepted_down_expansion": (
            highvol
            & (frame["close"] < frame["low20_prev"])
            & (frame["close_location"] <= 0.35)
            & (expansion >= 1.05)
            & (flow <= -0.02)
            & (large_flow <= -0.01)
            & downtrend
        ).fillna(False),
        "pullback_rejection_highvol": (
            highvol
            & downtrend
            & (frame["high"] >= frame["ema24"])
            & (frame["close_location"] <= 0.45)
            & (flow <= -0.02)
            & (frame["oi_pct_6"] <= 0.01)
        ).fillna(False),
        "oi_build_sell_acceptance": (
            highvol
            & (frame["close"] < frame["low20_prev"])
            & (frame["close_location"] <= 0.40)
            & (expansion >= 1.10)
            & (flow <= -0.02)
            & (frame["oi_pct_6"] >= 0.005)
            & (frame["funding_z_48"] >= -0.5)
        ).fillna(False),
        "shock_breakdown_continuation": (
            (pd.to_numeric(frame["atr_rank_240"], errors="coerce") >= 0.65)
            & (pd.to_numeric(frame["shock_ratio"], errors="coerce") >= 1.35)
            & (frame["return24"] <= -0.005)
            & (frame["close"] < frame["ema24"])
            & (frame["close_location"] <= 0.40)
            & (flow <= -0.03)
            & (frame["rvol20"] >= 1.20)
        ).fillna(False),
    }


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "mechanism": "highvol_downside_continuation_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for name in ("accepted_down_expansion", "pullback_rejection_highvol", "oi_build_sell_acceptance", "shock_breakdown_continuation"):
        for horizon in HORIZONS:
            signals = {}
            counts = {}
            for symbol, frame in frames.items():
                in_scope = (frame.index >= scope_start) & (frame.index <= scope_end)
                signal = _mechanisms(frame)[name] & in_scope
                signals[symbol] = signal.fillna(False).astype(bool)
                counts[symbol] = int(signal.sum())
            profile = _profile().with_horizon(horizon) if hasattr(_profile(), "with_horizon") else None
            if profile is None:
                from analysis.pipeline_contracts import ExecutionProfile
                profile = ExecutionProfile(profile_id=f"closed_candle_next_open_short_highvol_{horizon}", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))
            spec = ExperimentSpec(
                experiment_id=f"short_70k_highvol_{name}_h{horizon}",
                candidate_id="SHORT_70K_HIGHVOL_DOWNSIDE_RESEARCH",
                candidate_version="short_70k_highvol_downside_v1",
                sleeve="high_vol_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id="HIGH_VOL_TREND",
                symbols=SYMBOLS,
                execution_profile=profile,
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": name,
                "description": "Pre-registered high-volatility downside continuation or pullback rejection.",
                "horizon_bars": horizon,
                "signal_counts": counts,
                "selection": "pre_registered_no_parameter_selection",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": "short_70k_highvol_downside_search_v1",
        "report": "SHORT_70K_HIGHVOL_DOWNSIDE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "mechanisms": ["accepted_down_expansion", "pullback_rejection_highvol", "oi_build_sell_acceptance", "shock_breakdown_continuation"],
        "horizons": list(HORIZONS),
        "results": results,
        "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"},
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_highvol_downside_search_1h_730d_20260831.json")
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
