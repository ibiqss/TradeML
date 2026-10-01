# -*- coding: utf-8 -*-
"""Pre-registered context filters for the 730-day SHORT impulse core.

The baseline signal is frozen; this lab asks whether one additional causal
state feature can improve it without changing the mechanism or using future
returns.  The train-only ranking is followed by contract-native validation of
the selected rows.  Research-only: no candidate, bundle, or live mutation.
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
BASE_COST_BPS = 20.0


@dataclass(frozen=True)
class FilterSpec:
    name: str
    description: str
    gate: Callable[[pd.DataFrame], pd.Series]


def _regime(frame: pd.DataFrame) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    return table["regime_id"].reindex(frame.index).eq(REGIME).fillna(False) if table is not None else pd.Series(False, index=frame.index)


def _base(frame: pd.DataFrame) -> pd.Series:
    return (
        _regime(frame)
        & (frame["range_position48"] <= 0.40)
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


def _filters() -> tuple[FilterSpec, ...]:
    return (
        FilterSpec("baseline", "Frozen efficient downside impulse core.", lambda f: pd.Series(True, index=f.index)),
        FilterSpec("close_bottom10", "Signal candle closes in the bottom 10% of its range.", lambda f: f["close_location"] <= 0.10),
        FilterSpec("close_bottom15", "Signal candle closes in the bottom 15% of its range.", lambda f: f["close_location"] <= 0.15),
        FilterSpec("taker_buy46", "Taker-buy ratio remains at least 46%, separating accepted selling from a one-sided vacuum.", lambda f: f["taker_buy_ratio"] >= 0.46),
        FilterSpec("taker_buy45", "Taker-buy ratio remains at least 45%.", lambda f: f["taker_buy_ratio"] >= 0.45),
        FilterSpec("oi_not_building", "Six-hour OI change is not in the top expansion tail.", lambda f: f["oi_pct_6"] <= 0.007),
        FilterSpec("oi_moderate", "Six-hour OI change stays between -0.5% and +0.7%.", lambda f: f["oi_pct_6"].between(-0.005, 0.007)),
        FilterSpec("range_pos_upper_lowerhalf", "The lower-half signal is not at the absolute floor (range position >= 0.28).", lambda f: f["range_position48"] >= 0.28),
        FilterSpec("relative_weak", "Coin is weak versus its peer basket by at least 0.5% over 24h.", lambda f: f["relative_strength_24"] <= -0.005),
        FilterSpec("return_flat", "The prior 24h drift is no worse than -0.75%, avoiding an already-exhausted selloff.", lambda f: f["return24"] >= -0.0075),
        FilterSpec("shock_high", "The signal candle has range at least 2.5x prior ATR.", lambda f: f["shock_ratio"] >= 2.5),
        FilterSpec("bottom10_taker46", "Bottom-range close plus non-vacuum taker-buy ratio.", lambda f: (f["close_location"] <= 0.10) & (f["taker_buy_ratio"] >= 0.46)),
        FilterSpec("bottom10_rangepos", "Bottom-range close plus the upper part of the lower half.", lambda f: (f["close_location"] <= 0.10) & (f["range_position48"] >= 0.28)),
        FilterSpec("bottom10_oi_moderate", "Bottom-range close plus moderate OI change.", lambda f: (f["close_location"] <= 0.10) & f["oi_pct_6"].between(-0.005, 0.007)),
        FilterSpec("taker46_rangepos", "Taker-buy ratio plus upper lower-half location.", lambda f: (f["taker_buy_ratio"] >= 0.46) & (f["range_position48"] >= 0.28)),
        FilterSpec("weak_rangepos", "Relative weakness plus upper lower-half location.", lambda f: (f["relative_strength_24"] <= -0.005) & (f["range_position48"] >= 0.28)),
        FilterSpec("flat_rangepos", "Near-flat prior drift plus upper lower-half location.", lambda f: (f["return24"] >= -0.0075) & (f["range_position48"] >= 0.28)),
        FilterSpec("shock_rangepos", "Large shock plus upper lower-half location.", lambda f: (f["shock_ratio"] >= 2.5) & (f["range_position48"] >= 0.28)),
    )


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    idx = np.flatnonzero(signal.reindex(frame.index).fillna(False).to_numpy(bool))
    chosen: list[int] = []
    last = -10**9
    for i in idx:
        if frame.index[i] < start or frame.index[i] > end or i + horizon >= len(frame) or i - last < horizon:
            continue
        chosen.append(int(i)); last = int(i)
    return chosen


def _returns(frame: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    vals = []
    for i in events:
        entry = float(frame["open"].iloc[i + 1]); close = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            vals.append((entry - close) / entry * 10000.0 - BASE_COST_BPS)
    return np.asarray(vals, dtype=float)


def _stats(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
    wins = values[values > 0].sum(); losses = -values[values < 0].sum()
    return {"trades": int(values.size), "net_bps": float(values.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0).mean())}


def _coarse(frames: dict[str, pd.DataFrame], item: FilterSpec, horizon: int, scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    split = scope_start + (scope_end - scope_start) * 0.70
    train: list[np.ndarray] = []; hold: list[np.ndarray] = []; counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        sig = _base(frame) & item.gate(frame)
        ev = _events(frame, sig, horizon, scope_start, scope_end); counts[symbol] = len(ev)
        train.append(_returns(frame, [i for i in ev if frame.index[i] < split], horizon))
        hold.append(_returns(frame, [i for i in ev if frame.index[i] >= split], horizon))
    a = np.concatenate(train) if train else np.asarray([], dtype=float); b = np.concatenate(hold) if hold else np.asarray([], dtype=float)
    return {"train": _stats(a), "holdout": _stats(b), "counts": counts, "rank_score": float(a.sum()) if a.size >= 10 else -1e18}


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_context_v1", timeframe="1h", horizon_bars=exit_spec.horizon_bars, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50, top_n: int = 10) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values()); scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    # Lock the declared research window before either discovery or validation.
    # ``evaluate_experiment`` consumes the complete frame, so leaving the
    # historical regime labels untouched would silently score pre-scope bars
    # and make the report incomparable with the other 730-day labs.
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    filters = _filters(); coarse: list[dict[str, Any]] = []
    for item in filters:
        for horizon in HORIZONS:
            row = _coarse(frames, item, horizon, scope_start, scope_end)
            row.update({"filter": item.name, "description": item.description, "horizon_bars": horizon}); coarse.append(row)
    selected_keys = {(x["filter"], x["horizon_bars"]) for x in sorted(coarse, key=lambda x: x["rank_score"], reverse=True)[:max(1, int(top_n))]}
    data_snapshot = canonical_hash({s: {"rows": len(x), "start": x.index.min().isoformat(), "end": x.index.max().isoformat()} for s, x in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": x.attrs.get("oi_source", "unknown")} for s, x in frames.items()})
    validation: list[dict[str, Any]] = []
    for item in filters:
        for horizon in HORIZONS:
            if (item.name, horizon) not in selected_keys: continue
            exit_spec = ExitSpec(f"fixed_{horizon}", horizon)
            spec = ExperimentSpec(experiment_id=f"short_70k_context_{item.name}_h{horizon}", candidate_id="SHORT_70K_CONTEXT_FILTER_RESEARCH", candidate_version="short_70k_context_filter_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(exit_spec), exit_spec=exit_spec, data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
            signals = {s: (_base(frame) & item.gate(frame)).fillna(False).astype(bool) for s, frame in frames.items()}
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"filter": item.name, "description": item.description, "horizon_bars": horizon, "selection": "train_70_percent_rank_then_contract_validation", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}; validation.append(result)
    return {"schema_version": "short_70k_context_filter_search_v1", "report": "SHORT_70K_CONTEXT_FILTER_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_fraction": 0.70, "holdout_days": max(1, int(round(scope_days * 0.30)))}, "search_policy": {"base_family": "downside_impulse_efficient08_breadth0", "filters": [x.name for x in filters], "horizons": list(HORIZONS), "base_cost_bps": BASE_COST_BPS, "selection": "train-only coarse rank; top_n contract validation", "no_promotion": True}, "coarse_discovery": coarse, "selected": sorted(selected_keys), "full_validation": validation, "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash({"coarse": coarse, "validation": validation})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--top-n", type=int, default=10); parser.add_argument("--save", default="analysis/reports/short_70k_context_filter_search_1h_730d_20260830.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n))); path = save_report(report, args.save); print(f"Saved: {path} | coarse={len(report['coarse_discovery'])} selected={len(report['selected'])} full={len(report['full_validation'])}")
    for result in sorted(report["full_validation"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True): print(result["mechanism_research"]["filter"], result["mechanism_research"]["horizon_bars"], result["pooled"]["full"].get("trade_count"), round(float(result["pooled"]["full"].get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
