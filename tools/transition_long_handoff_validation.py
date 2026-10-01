# -*- coding: utf-8 -*-
"""Research-only validation of causal regime-handoff LONG mechanisms.

Canonical TRANSITION is a broad hand-off bucket.  These hypotheses make the
directional hand-off explicit using only the *previously closed* regime label
and current-candle context.  Each family remains standalone and is pooled only
across BTC/ETH/SOL; no family union or live/shadow artifact is produced.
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


REPORT_VERSION = "transition_long_handoff_validation_v1"
REGIME = "TRANSITION"
WINDOWS = (3, 6, 12)
HORIZONS = (720, 960, 1440)
MECHANISMS = ("lowvol_handoff_breakout", "lowvol_handoff_reclaim", "shock_handoff_reclaim", "trend_handoff_pullback")


def _previous_regime(frame: pd.DataFrame) -> pd.Series:
    table = frame.attrs["_contract_regime_table"]
    return table["regime_id"].reindex(frame.index).shift(1)


def _condition(frame: pd.DataFrame, name: str, window: int) -> pd.Series:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index)
    previous = _previous_regime(frame)
    age_ok = frame["transition_age"].between(1, int(window))
    transition = regime.eq(REGIME)
    if name == "lowvol_handoff_breakout":
        setup = (
            transition & previous.eq("SIDEWAYS_LOWVOL") & age_ok
            & (frame["close"] > frame["high48_prev"])
            & (frame["close_location"] >= 0.55)
            & (frame["range_ratio"] >= 1.0)
            & (frame["rvol20"] >= 0.8)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    elif name == "lowvol_handoff_reclaim":
        setup = (
            transition & previous.eq("SIDEWAYS_LOWVOL") & age_ok
            & (frame["low"] <= frame["ema24"])
            & (frame["close"] > frame["ema24"])
            & (frame["close_location"] >= 0.55)
            & (frame["return24"] >= 0.0)
            & (frame["flow_delta"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    elif name == "shock_handoff_reclaim":
        setup = (
            transition & previous.eq("SIDEWAYS_SHOCK") & age_ok
            & (frame["close"] > frame["ema24"])
            & (frame["close_location"] >= 0.60)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] <= 0.0)
            & (frame["funding_z_48"] <= 0.0)
        )
    elif name == "trend_handoff_pullback":
        setup = (
            transition & previous.eq("HIGH_VOL_TREND") & age_ok
            & (frame["low"] <= frame["ema24"])
            & (frame["close"] > frame["ema24"])
            & (frame["close_location"] >= 0.55)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    else:
        raise ValueError(name)
    return setup.fillna(False).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_handoff_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 730, random_runs: int = 10) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    holdout_days = max(1, int(round(scope_days * 0.30)))
    snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for name in MECHANISMS:
        for window in WINDOWS:
            signals = {s: (_condition(frames[s], name, window) & (frames[s].index >= start)) for s in SYMBOLS}
            for horizon in HORIZONS:
                spec = ExperimentSpec(
                    experiment_id=f"transition_handoff_{name}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_LONG_HANDOFF_VALIDATION",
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
                    "event_policy": "previous closed regime -> current TRANSITION hand-off; canonical non-overlap",
                    "params": {"entry_window_bars": window, "horizon_bars": horizon},
                    "scope_days": int(scope_days),
                    "selection": "pre-declared handoff families; no holdout/recent selection",
                }
                results.append(result)
                full = result.get("pooled", {}).get("full", {})
                hold = result.get("pooled", {}).get("holdout", {})
                print(name, "w", window, "h", horizon, "status", result.get("status"), "n", full.get("trade_count"), "net", round(float(full.get("net_return_bps") or 0.0), 1), "pf", full.get("pf"), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), flush=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_HANDOFF_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "holdout_days": holdout_days, "end": end.isoformat()},
        "selection_policy": "pre-declared causal regime-handoff families; no holdout/recent selection; no promotion",
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--save", default="analysis/reports/transition_long_handoff_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
