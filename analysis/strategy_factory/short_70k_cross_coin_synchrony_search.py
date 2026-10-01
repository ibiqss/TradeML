# -*- coding: utf-8 -*-
"""Cross-coin synchrony/lead-lag overlay search for the SHORT core.

This research-only experiment keeps the frozen causal downside-impulse core
and asks whether a contemporaneous or recent peer signal improves selection.
The overlay is fit by a pre-registered finite set, then each variant is
evaluated by the canonical contract; no candidate or runtime state is written.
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
HORIZON = 48


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[(scoped.index < start) | (scoped.index > end), "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _core(frame: pd.DataFrame) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    regime = table["regime_id"].reindex(frame.index).eq(REGIME).fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=frame.index)
    return regime & (frame["range_position48"] <= 0.40) & (frame["return24"] <= 0.0) & (frame["close"] < frame["ema24"]) & (frame["flow_delta"] <= -0.05) & (frame["rvol20"] >= 1.20) & (frame["compression_ratio96"] <= 1.0) & (frame["efficiency_96"] >= 0.08) & (frame["shock_ratio"] >= 1.0) & (frame["atr_rank_240"] <= 0.65) & (frame["peer_basket_return_24"] <= 0.0)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_cross_coin_synchrony_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 30) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, scope_end = _scope(frames, scope_days)
    profile = _profile()
    core = {symbol: _core(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
    aligned = pd.DataFrame({symbol: series.astype(int) for symbol, series in core.items()}).fillna(0)
    sync_count = aligned.sum(axis=1)
    peer_recent = pd.DataFrame({
        symbol: aligned.drop(columns=[symbol]).shift(1).rolling(3, min_periods=1).sum().sum(axis=1)
        for symbol in SYMBOLS
    }).fillna(0)
    peer_recent5 = pd.DataFrame({
        symbol: aligned.drop(columns=[symbol]).shift(1).rolling(5, min_periods=1).sum().sum(axis=1)
        for symbol in SYMBOLS
    }).fillna(0)
    overlays = {
        "core": {symbol: core[symbol] for symbol in SYMBOLS},
        "sync2": {symbol: core[symbol] & (sync_count.reindex(core[symbol].index).fillna(0) >= 2) for symbol in SYMBOLS},
        "sync3": {symbol: core[symbol] & (sync_count.reindex(core[symbol].index).fillna(0) >= 3) for symbol in SYMBOLS},
        "peer_lead3": {symbol: core[symbol] & (peer_recent[symbol].reindex(core[symbol].index).fillna(0) >= 1) for symbol in SYMBOLS},
        "peer_lead5": {symbol: core[symbol] & (peer_recent5[symbol].reindex(core[symbol].index).fillna(0) >= 1) for symbol in SYMBOLS},
        "peer_confluence2of3": {symbol: core[symbol] & (peer_recent[symbol].reindex(core[symbol].index).fillna(0) >= 2) for symbol in SYMBOLS},
    }
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "overlay": "cross_coin_synchrony_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for name, signals in overlays.items():
        spec = ExperimentSpec(experiment_id=f"short_70k_cross_coin_{name}", candidate_id="SHORT_70K_CROSS_COIN_SYNCHRONY_RESEARCH", candidate_version="short_70k_cross_coin_synchrony_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "cross_coin_synchrony_overlay", "overlay": name, "description": "Frozen downside impulse core with contemporaneous/recent peer-signal synchrony.", "selection": "pre_registered_overlay_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
        results.append(result)
        full = result.get("pooled", {}).get("full", {}); print(name, full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))
    return {"schema_version": "short_70k_cross_coin_synchrony_search_v1", "report": "SHORT_70K_CROSS_COIN_SYNCHRONY_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "overlays": list(overlays), "results": results, "report_hash": canonical_hash({"results": results, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=30); parser.add_argument("--save", default="analysis/reports/short_70k_cross_coin_synchrony_search_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path}")


if __name__ == "__main__":
    main()
