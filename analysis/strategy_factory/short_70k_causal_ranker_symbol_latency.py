# -*- coding: utf-8 -*-
"""Exact causal-ranker replay with train-selected per-symbol setup latency.

The base signal is the score-only causal ranker (not the context-gated
variant), matching the near-qualified H96 study.  A setup delay of 0/1/2/4
closed bars is selected independently per symbol on train data only.  This is
an execution-profile clarification, not a full-sample timing optimization.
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
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import QUANTILES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
HORIZONS = (48, 96)
DELAYS = (0, 1, 2, 4)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_causal_ranker_symbol_latency_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _value(frame: pd.DataFrame, timestamp: pd.Timestamp, horizon: int) -> float | None:
    pos = int(frame.index.get_loc(timestamp))
    if pos + int(horizon) >= len(frame): return None
    entry = float(frame["open"].iloc[pos + 1]); close = float(frame["close"].iloc[pos + int(horizon)])
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(close): return None
    return float((entry - close) / entry * 10_000.0 - 20.0)


def _stats(values: list[float]) -> dict[str, Any]:
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    if not len(a): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum()); neg = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(a.mean())}


def _base_ranker(frame: pd.DataFrame, regime_mask: pd.Series, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, dict[str, Any]]:
    x = _features(frame); y = _target(frame, horizon)
    train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
    try:
        _, scores, medians = _train_model(x, y, train_mask)
    except ValueError:
        return pd.Series(False, index=frame.index), {}
    options: list[dict[str, Any]] = []
    for quantile in QUANTILES:
        threshold = float(scores.loc[train_mask].quantile(quantile))
        signal = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
        values = [_value(frame, ts, horizon) for ts in _events(frame, signal, horizon, start, split)]
        values = [value for value in values if value is not None]
        options.append({"quantile": float(quantile), "threshold": threshold, "train": _stats(values)})
    eligible = [item for item in options if int(item["train"]["trades"]) >= 20]
    choice = max(eligible or options, key=lambda item: float(item["train"].get("net_bps") or -1e18))
    signal = regime_mask & (scores >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)
    return signal.fillna(False).astype(bool), {"quantile": choice["quantile"], "threshold": choice["threshold"], "train": choice["train"], "medians": medians}


def _shift(signal: pd.Series, regime_mask: pd.Series, delay: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    carried = signal.astype(bool).shift(int(delay), fill_value=False)
    return (carried & regime_mask.astype(bool) & (signal.index >= start) & (signal.index < end)).fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}; tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}; start, split, end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); validations: list[dict[str, Any]] = []; selections: dict[str, Any] = {}
    for regime in REGIMES:
        selections[regime] = {}
        for horizon in HORIZONS:
            base: dict[str, pd.Series] = {}; masks: dict[str, pd.Series] = {}; base_meta: dict[str, Any] = {}; delays: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); masks[symbol] = mask; signal, meta = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end); base[symbol] = signal; base_meta[symbol] = {key: value for key, value in meta.items() if key != "medians"}
                tested: list[dict[str, Any]] = []
                for delay in DELAYS:
                    delayed = _shift(signal, mask, delay, start, end); vals = [_value(frame, ts, horizon) for ts in _events(frame, delayed, horizon, start, split)]; vals = [value for value in vals if value is not None]; tested.append({"delay_bars": int(delay), "train": _stats(vals)})
                eligible = [row for row in tested if int(row["train"]["trades"]) >= 20]; pick = max(eligible or tested, key=lambda row: float(row["train"].get("net_bps") or -1e18)); delays[symbol] = {"selected": pick, "tested": tested}
            selected_delays = {symbol: int(item["selected"]["delay_bars"]) for symbol, item in delays.items()}; signals = {symbol: _shift(base[symbol], masks[symbol], selected_delays[symbol], start, end) for symbol in frames}
            selections[regime][str(horizon)] = {"ranker": base_meta, "delay_selection": delays, "selected_delays": selected_delays}
            spec = ExperimentSpec(experiment_id=f"short_70k_causal_ranker_symbol_latency_{regime}_{horizon}", candidate_id="SHORT_70K_CAUSAL_RANKER_SYMBOL_LATENCY", candidate_version="short_70k_causal_ranker_symbol_latency_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({"base": "causal_score_only_ranker", "delays": list(DELAYS), "selection": "train_only_per_symbol"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_score_ranker_per_symbol_setup_latency", "regime": regime, "horizon_bars": int(horizon), "selected_delays": selected_delays, "selection": "exact_score_only_ranker; quantile and per-symbol setup delay train_only", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}; validations.append(result)
    return {"schema_version": "short_70k_causal_ranker_symbol_latency_v1", "report": "SHORT_70K_CAUSAL_RANKER_SYMBOL_LATENCY", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"base": "causal_score_only_ranker", "horizons": list(HORIZONS), "delays": list(DELAYS), "selection": "train_only_per_symbol", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selections, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selections, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_causal_ranker_symbol_latency_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0), 1), r.get("status"), r.get("hard_failures")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
