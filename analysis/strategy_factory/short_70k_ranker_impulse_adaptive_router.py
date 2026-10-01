# -*- coding: utf-8 -*-
"""Bounded two-family adaptive router for SHORT research.

Only the previously robust downside impulse and the causal ranker are
available.  At each closed candle the router may select a currently active
family using only that family's completed, historical outcomes.  Router
configuration is selected on the training segment and the canonical evaluator
checks all durability gates on the unchanged full stream.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _features, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import _build_signal, _select  # noqa: E402
from analysis.strategy_factory.short_70k_causal_mechanism_router_search import _causal_router, _impulse  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
HORIZONS = (48, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0

CONFIGS = tuple(
    {"window_bars": window, "min_history": minimum, "score": "mean", "fallback": fallback}
    for window in (720, 1440, 2160)
    for minimum in (4, 8, 12)
    for fallback in ("downside_impulse", "ranker")
)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_ranker_impulse_adaptive_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _value(frame: pd.DataFrame, timestamp: pd.Timestamp, horizon: int) -> float | None:
    pos = int(frame.index.get_loc(timestamp))
    if pos + int(horizon) >= len(frame):
        return None
    entry = float(frame["open"].iloc[pos + 1]); close = float(frame["close"].iloc[pos + int(horizon)])
    if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(close):
        return None
    return float((entry - close) / entry * 10_000.0 - 20.0)


def _stats(values: list[float]) -> dict[str, Any]:
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum()); neg = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(a.mean())}


def _route(frame: pd.DataFrame, candidates: dict[str, pd.Series], *, horizon: int, start: pd.Timestamp, end: pd.Timestamp, config: dict[str, Any]) -> tuple[pd.Series, dict[str, Any]]:
    # The shared router enforces completed-outcome availability.  Keeping only
    # two candidates makes the hypothesis interpretable and prevents a weak
    # third family from changing the event universe.
    return _causal_router(frame, candidates, horizon=horizon, start=start, end=end, config=config)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50, top_configs: int = 3) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"family": "ranker_impulse_adaptive_router", "features": "causal_ranker_context_gate", "impulse": "fixed_downside_impulse"})
    selected: dict[str, Any] = {}; validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in HORIZONS:
            candidate_by_symbol: dict[str, dict[str, pd.Series]] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                x = _features(frame)
                ranker = pd.Series(False, index=frame.index)
                choice = _select(frame, mask, x, horizon=horizon, start=start, split=split, end=end)
                if choice:
                    ranker = _build_signal(frame, mask, x, choice, start=start, end=end, horizon=horizon)
                candidate_by_symbol[symbol] = {"downside_impulse": (_impulse(frame) & mask).fillna(False).astype(bool), "ranker": ranker.fillna(False).astype(bool)}

            config_rows: list[dict[str, Any]] = []
            for config in CONFIGS:
                train_values: list[float] = []; hold_values: list[float] = []; full_values: list[float] = []; diagnostics: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    routed, diag = _route(frame, candidate_by_symbol[symbol], horizon=horizon, start=start, end=end, config=config)
                    events = [ts for ts in frame.index[routed.to_numpy(dtype=bool)] if int(frame.index.get_loc(ts)) + horizon < len(frame)]
                    for ts in events:
                        value = _value(frame, ts, horizon)
                        if value is None: continue
                        full_values.append(value)
                        (train_values if ts < split else hold_values).append(value)
                    diagnostics[symbol] = diag
                config_rows.append({"config": config, "train": _stats(train_values), "holdout": _stats(hold_values), "full": _stats(full_values), "diagnostics": diagnostics})
            eligible = [row for row in config_rows if int(row["train"]["trades"]) >= 20]
            ordered = sorted(eligible or config_rows, key=lambda row: (-float(row["train"].get("net_bps") or -1e18), str(row["config"])))
            chosen = ordered[0] if ordered else None
            selected[regime][str(horizon)] = {"selected_config": chosen["config"] if chosen else None, "train": chosen["train"] if chosen else None, "holdout": chosen["holdout"] if chosen else None, "full": chosen["full"] if chosen else None, "tested_config_count": len(config_rows), "shortlist": [{"config": r["config"], "train": r["train"], "holdout": r["holdout"], "full": r["full"]} for r in ordered[:max(1, int(top_configs))]]}
            if not chosen:
                continue
            signals: dict[str, pd.Series] = {}; route_meta: dict[str, Any] = {}
            for symbol, frame in frames.items():
                signals[symbol], route_meta[symbol] = _route(frame, candidate_by_symbol[symbol], horizon=horizon, start=start, end=end, config=chosen["config"])
            spec = ExperimentSpec(experiment_id=f"short_70k_ranker_impulse_adaptive_{regime}_{horizon}", candidate_id="SHORT_70K_RANKER_IMPULSE_ADAPTIVE", candidate_version="short_70k_ranker_impulse_adaptive_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_two_family_adaptive_router", "regime": regime, "horizon_bars": int(horizon), "selected_config": chosen["config"], "selection": "train_only_config; runtime uses only completed past event returns", "mechanisms": ["downside_impulse", "ranker"], "route_diagnostics": route_meta, "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validations.append(result)
    return {"schema_version": "short_70k_ranker_impulse_adaptive_v1", "report": "SHORT_70K_RANKER_IMPULSE_ADAPTIVE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": ["downside_impulse", "ranker"], "configs": list(CONFIGS), "selection": "train_only", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--top-configs", type=int, default=3); parser.add_argument("--save", default="analysis/reports/short_70k_ranker_impulse_adaptive_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_configs=max(1, int(args.top_configs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for item in report["canonical_validation"]:
        full = item.get("pooled", {}).get("full", {}); recent = item.get("pooled", {}).get("recent_120d", {}); hold = item.get("pooled", {}).get("holdout", {}); m = item.get("mechanism_research", {}); print(m.get("regime"), m.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0), 1), round(float(recent.get("net_return_bps") or 0), 1), round(float(hold.get("net_return_bps") or 0), 1), item.get("status"), item.get("hard_failures"))


if __name__ == "__main__": main()
