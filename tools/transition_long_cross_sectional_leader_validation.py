# -*- coding: utf-8 -*-
"""Research-only cross-sectional leader mechanisms for TRANSITION LONG.

This is a standalone mechanism family: at a given closed candle, only the
relative leader among BTC/ETH/SOL may signal.  The family is pooled across the
three symbols, but no other regime or mechanism is mixed in.  The module emits
full contract evidence only; it cannot create a strategy candidate, bundle,
shadow config, or live config.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from tools.transition_episode_long_search import SYMBOLS, _load_frames, _prepare  # noqa: E402


REPORT_VERSION = "transition_long_cross_sectional_leader_validation_v1"
REGIME = "TRANSITION"
WINDOWS = (6, 12, 24)
HORIZONS = (720, 960, 1440)
MECHANISMS = ("leader_breakout_sponsored", "leader_pullback_reclaim", "leader_compression_expansion", "leader_vwap_reclaim")


def _leader_mask(frames: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    values = pd.DataFrame({s: pd.to_numeric(f["relative_strength_24"], errors="coerce") for s, f in frames.items()})
    # Ties are deliberately excluded.  A leader must be strictly stronger than
    # both peers, avoiding a hidden multi-coin union at the same timestamp.
    rank = values.rank(axis=1, method="min", ascending=False)
    return {s: rank[s].eq(1) & values[s].gt(0.0) for s in frames}


def _condition(frame: pd.DataFrame, name: str, leader: pd.Series, window: int) -> pd.Series:
    age_ok = frame["transition_age"].between(1, int(window))
    leader = leader.reindex(frame.index).fillna(False)
    if name == "leader_breakout_sponsored":
        base = (
            (frame["close"] > frame["high48_prev"])
            & (frame["close_location"] >= 0.55)
            & (frame["range_ratio"] >= 1.0)
            & (frame["rvol20"] >= 0.8)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    elif name == "leader_pullback_reclaim":
        base = (
            (frame["low"] <= frame["ema24"])
            & (frame["close"] > frame["ema24"])
            & (frame["close_location"] >= 0.55)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    elif name == "leader_compression_expansion":
        base = (
            (frame["compression_ratio96"].shift(1) <= 1.0)
            & (frame["range_ratio"] >= 1.1)
            & (frame["rvol20"] >= 1.0)
            & (frame["close_location"] >= 0.60)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    elif name == "leader_vwap_reclaim":
        base = (
            (frame["close"] > frame["vwap24"])
            & (frame["close"].shift(1) <= frame["vwap24"].shift(1))
            & (frame["vwap24_slope"] >= 0.0)
            & (frame["close_location"] >= 0.55)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= 0.0)
        )
    else:
        raise ValueError(name)
    return (base & leader & age_ok).fillna(False).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_cross_sectional_leader_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 730, random_runs: int = 30) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    leaders = _leader_mask(frames)
    holdout_days = max(1, int(round(scope_days * 0.30)))
    snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for name in MECHANISMS:
        for window in WINDOWS:
            signals = {s: _condition(frames[s], name, leaders[s], window) & (frames[s].index >= start) for s in SYMBOLS}
            for horizon in HORIZONS:
                spec = ExperimentSpec(
                    experiment_id=f"transition_cross_sectional_{name}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_CROSS_SECTIONAL_LEADER_VALIDATION",
                    candidate_version=REPORT_VERSION,
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=snapshot,
                    context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in SYMBOLS}),
                    holdout_days=holdout_days,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260902,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "mechanism": name,
                    "entry_policy": "strict relative leader among BTC/ETH/SOL, Transition age within declared window",
                    "params": {"entry_window_bars": window, "horizon_bars": horizon},
                    "scope_days": int(scope_days),
                    "selection": "pre-declared mechanism catalog; no holdout/recent selection",
                }
                results.append(result)
                full = result.get("pooled", {}).get("full", {})
                hold = result.get("pooled", {}).get("holdout", {})
                print(name, "w", window, "h", horizon, "status", result.get("status"), "n", full.get("trade_count"), "net", round(float(full.get("net_return_bps") or 0.0), 1), "pf", full.get("pf"), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), flush=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_CROSS_SECTIONAL_LEADER_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "holdout_days": holdout_days, "end": end.isoformat()},
        "selection_policy": "pre-declared causal cross-sectional leader families; no holdout/recent selection; no promotion",
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--save", default="analysis/reports/transition_long_cross_sectional_leader_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
