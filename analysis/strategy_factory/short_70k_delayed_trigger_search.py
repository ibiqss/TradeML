# -*- coding: utf-8 -*-
"""Causal delayed-trigger research for the frozen SHORT family router.

The setup candle is not treated as an immediate entry.  A trigger may occur
only on a later closed candle within a small, pre-registered window and must
show either a failed EMA pullback or a fresh downside break.  The trigger bar
then follows the normal N -> N+1 open contract.  This is research-only and
does not alter the router or any runtime configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_router_feature_filter_search import _base_signal, _profile, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_symbol_family_router_search import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
WINDOWS = (1, 3, 6)
HORIZON = 48
SCOPE_DAYS = 730


def _latest_setup(base: np.ndarray, i: int, window: int) -> int | None:
    start = max(0, i - int(window))
    hits = np.flatnonzero(base[start:i])
    return int(start + hits[-1]) if len(hits) else None


def _delayed_signal(frame: pd.DataFrame, base: pd.Series, variant: str, window: int) -> pd.Series:
    base_values = base.fillna(False).to_numpy(dtype=bool)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    ema24 = pd.to_numeric(frame["ema24"], errors="coerce").to_numpy(dtype=float)
    flow = pd.to_numeric(frame["flow_delta"], errors="coerce").to_numpy(dtype=float)
    result = np.zeros(len(frame), dtype=bool)
    for i in range(len(frame)):
        j = _latest_setup(base_values, i, window)
        if j is None or i <= j or i >= len(frame) - 1:
            continue
        # A delayed trigger must be a genuine later bar, not the setup itself.
        if not (np.isfinite(close[i]) and np.isfinite(flow[i])):
            continue
        prior_high = np.nanmax(high[j:i]) if i > j else np.nan
        prior_low = np.nanmin(low[j:i]) if i > j else np.nan
        if variant == "pullback_rejection":
            # Setup may bounce into EMA24, but the closed trigger must reject
            # it with negative flow and remain below the setup close.
            result[i] = bool(
                np.isfinite(ema24[i])
                and high[i] >= ema24[i]
                and close[i] < ema24[i]
                and close[i] <= close[j]
                and flow[i] <= -0.02
                and np.isfinite(prior_high)
                and prior_high >= ema24[i]
            )
        elif variant == "downside_break":
            # After the setup, wait for a fresh lower close rather than
            # selling the first impulse candle.
            result[i] = bool(
                close[i] < close[j]
                and close[i] < low[i - 1]
                and flow[i] <= -0.02
                and np.isfinite(prior_low)
                and low[i] <= prior_low
            )
        elif variant == "failed_retest":
            # A bounce is followed by a lower close and a weak candle location;
            # all terms are known at the trigger close.
            loc = float(frame["close_location"].iloc[i]) if np.isfinite(frame["close_location"].iloc[i]) else np.nan
            result[i] = bool(
                np.isfinite(ema24[i])
                and np.isfinite(loc)
                and prior_high > close[j]
                and high[i] < prior_high
                and close[i] < close[j]
                and close[i] < ema24[i]
                and loc <= 0.45
                and flow[i] <= -0.02
            )
    return pd.Series(result, index=frame.index)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    families = {family.name: family for family in _families()}
    # Freeze the prior router choice.  This lab changes only trigger timing.
    router_path = Path("analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json")
    router = json.loads(router_path.read_text(encoding="utf-8"))
    selected = router.get("selected_family_by_symbol") or {}
    if set(selected) != set(SYMBOLS):
        raise RuntimeError(f"missing router selection: {selected}")
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "trigger": "delayed_pullback_or_break_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for variant in ("pullback_rejection", "downside_break", "failed_retest"):
        for window in WINDOWS:
            signals: dict[str, pd.Series] = {}
            counts: dict[str, int] = {}
            for symbol, frame in frames.items():
                family = families[str(selected[symbol])]
                base = _base_signal(frame, family)
                in_scope = (frame.index >= scope_start) & (frame.index <= scope_end)
                signal = _delayed_signal(frame, base, variant, window) & in_scope
                signals[symbol] = signal.fillna(False).astype(bool)
                counts[symbol] = int(signal.sum())
            # Profile is recreated with the same costs and horizon as the
            # frozen router; the trigger bar is the new signal candle.
            from analysis.pipeline_contracts import ExecutionProfile
            profile = ExecutionProfile(profile_id=f"closed_candle_next_open_short_delayed_{variant}_{window}", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))
            spec = ExperimentSpec(experiment_id=f"short_70k_delayed_{variant}_w{window}", candidate_id="SHORT_70K_DELAYED_TRIGGER_RESEARCH", candidate_version="short_70k_delayed_trigger_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": variant, "window_bars": window, "router_artifact": router_path.as_posix(), "selected_family_by_symbol": selected, "selection": "pre_registered_delayed_trigger_no_parameter_selection", "signal_counts": counts, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": "short_70k_delayed_trigger_search_v1", "report": "SHORT_70K_DELAYED_TRIGGER_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "router_selection": {"source_artifact": router_path.as_posix(), "selected_family_by_symbol": selected, "selection_not_repeated": True}, "variants": ["pullback_rejection", "downside_break", "failed_retest"], "windows": list(WINDOWS), "results": results, "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_delayed_trigger_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("window_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
