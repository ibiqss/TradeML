# -*- coding: utf-8 -*-
"""Causal, train-only ML ranker for the active SHORT regimes.

The model sees only closed-candle features available at signal time and is
fit separately per symbol/regime/horizon.  Quantile selection is made on the
training segment; the untouched holdout is reported by the canonical replay.
This is an exploratory research artifact, never a candidate or live bundle.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 96, 144, 192, 288)
QUANTILES = (0.70, 0.80, 0.90, 0.95)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0

BASE_FEATURES = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
)


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    return start, start + (end - start) * 0.70, end


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    value = pd.DataFrame(index=frame.index)
    for name in BASE_FEATURES:
        value[name] = pd.to_numeric(frame.get(name, np.nan), errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    value["close_ema24_gap"] = close / pd.to_numeric(frame["ema24"], errors="coerce") - 1.0
    value["ema24_ema96_gap"] = pd.to_numeric(frame["ema24"], errors="coerce") / pd.to_numeric(frame["ema96"], errors="coerce") - 1.0
    value["range_ratio"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
    return value.replace([np.inf, -np.inf], np.nan)


def _target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (entry - exit_price) / entry * 10_000.0 - COST_BPS


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    out: list[float] = []
    for timestamp in events:
        position = int(frame.index.get_loc(timestamp))
        if position + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[position + 1]); exit_price = float(frame["close"].iloc[position + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10_000.0 - COST_BPS)
    return out


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_causal_ranker_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _train_model(x: pd.DataFrame, y: pd.Series, mask: pd.Series) -> tuple[HistGradientBoostingRegressor, pd.Series, dict[str, float]]:
    train = x.index[mask & y.notna()]
    if len(train) < 40:
        raise ValueError("insufficient training rows")
    medians = x.loc[train].median().fillna(0.0)
    x_train = x.loc[train].fillna(medians).fillna(0.0)
    model = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5.0, random_state=20260901)
    model.fit(x_train, y.loc[train].to_numpy(dtype=float))
    scores = pd.Series(model.predict(x.fillna(medians).fillna(0.0)), index=x.index, dtype=float)
    return model, scores, {str(k): float(v) for k, v in medians.items()}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10, top_per_regime: int = 3) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    models: dict[str, dict[str, Any]] = {}; screened: list[dict[str, Any]] = []
    for regime in REGIMES:
        models[regime] = {}
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            x = _features(frame)
            for horizon in HORIZONS:
                y = _target(frame, horizon)
                train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
                try:
                    _, scores, medians = _train_model(x, y, train_mask)
                except ValueError:
                    continue
                train_scores = scores.loc[train_mask]
                choices: list[dict[str, Any]] = []
                for quantile in QUANTILES:
                    threshold = float(train_scores.quantile(quantile))
                    signal = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
                    events = _events(frame, signal, horizon, start, end)
                    train_events = [event for event in events if event < split]; holdout_events = [event for event in events if event >= split]
                    train = _stats(_values(frame, train_events, horizon)); holdout = _stats(_values(frame, holdout_events, horizon)); full = _stats(_values(frame, events, horizon))
                    choices.append({"quantile": float(quantile), "threshold": threshold, "train": train, "holdout": holdout, "full": full})
                eligible = [choice for choice in choices if int(choice["train"]["trades"]) >= 20]
                chosen = max(eligible or choices, key=lambda choice: float(choice["train"].get("net_bps") or -1e18))
                models[regime][symbol + f"@{horizon}"] = {"scores": scores, "medians": medians, "chosen": chosen, "regime_mask": regime_mask, "x": x}
                screened.append({"regime": regime, "symbol": symbol, "horizon_bars": int(horizon), "chosen": chosen})

    shortlist: dict[str, list[dict[str, Any]]] = {}; selected: dict[str, dict[str, Any]] = {}; validation: list[dict[str, Any]] = []
    for regime in REGIMES:
        ranked: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            picks: dict[str, dict[str, Any]] = {}; signals: dict[str, pd.Series] = {}; train_values: list[float] = []; holdout_values: list[float] = []; full_values: list[float] = []
            for symbol, frame in frames.items():
                item = models.get(regime, {}).get(symbol + f"@{horizon}")
                if not item: continue
                chosen = item["chosen"]; threshold = float(chosen["threshold"]); signal = item["regime_mask"] & (item["scores"] >= threshold) & (frame.index >= start) & (frame.index < end)
                signals[symbol] = signal; events = _events(frame, signal, horizon, start, end); train_values.extend(_values(frame, [event for event in events if event < split], horizon)); holdout_values.extend(_values(frame, [event for event in events if event >= split], horizon)); full_values.extend(_values(frame, events, horizon)); picks[symbol] = {"quantile": chosen["quantile"], "threshold": threshold, "train": chosen["train"], "holdout": chosen["holdout"], "full": chosen["full"]}
            train = _stats(train_values); holdout = _stats(holdout_values); full = _stats(full_values); ranked.append({"regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": picks, "train": train, "holdout": holdout, "full": full, "selection_score": float(train.get("net_bps") or -1e18) if int(train.get("trades") or 0) >= 20 else -1e18})
        ordered = sorted(ranked, key=lambda item: (-float(item["selection_score"]), int(item["horizon_bars"]))); shortlist[regime] = ordered[:max(1, int(top_per_regime))]; selected[regime] = ordered[0] if ordered else {}
        for choice in shortlist[regime]:
            horizon = int(choice["horizon_bars"]); signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                item = models.get(regime, {}).get(symbol + f"@{horizon}"); signal = pd.Series(False, index=frame.index)
                if item: signal = item["regime_mask"] & (item["scores"] >= float(choice["selected_by_symbol"].get(symbol, {}).get("threshold", np.inf))) & (frame.index >= start) & (frame.index < end)
                signals[symbol] = signal
            spec = ExperimentSpec(experiment_id=f"short_70k_causal_ranker_{regime}_{horizon}", candidate_id="SHORT_70K_CAUSAL_RANKER", candidate_version="short_70k_causal_ranker_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()}), context_snapshot_id=canonical_hash({"features": list(BASE_FEATURES), "model": "HistGradientBoostingRegressor"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_ml_ranker", "regime": regime, "horizon_bars": horizon, "selected_by_symbol": {symbol: {"quantile": item.get("quantile"), "threshold": item.get("threshold")} for symbol, item in choice["selected_by_symbol"].items()}, "selection": "train_only_per_symbol_model_and_score_quantile", "features": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"], "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}; validation.append(result)

    return {"schema_version": "short_70k_causal_ranker_v1", "report": "SHORT_70K_CAUSAL_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "features": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"], "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "selection": "train_only_per_symbol_model_and_score_quantile", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "shortlist_by_regime": shortlist, "screened": screened, "canonical_validation": validation, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(item.get("status"), item.get("mechanism_research", {}).get("regime"), item.get("mechanism_research", {}).get("horizon_bars")) for item in validation]})}


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float); array = array[np.isfinite(array)]
    if not len(array): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(array[array > 0].sum()); neg = float(-array[array < 0].sum()); return {"trades": int(len(array)), "net_bps": float(array.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(array.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=10); parser.add_argument("--top-per-regime", type=int, default=3); parser.add_argument("--save", default="analysis/reports/short_70k_causal_ranker_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_per_regime=max(1, int(args.top_per_regime))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, item in report["selected_by_regime"].items(): print(regime, item.get("horizon_bars"), item.get("full", {}).get("trades"), round(float(item.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(item.get("holdout", {}).get("net_bps") or 0.0), 1))
    for item in report["canonical_validation"]:
        full = item.get("pooled", {}).get("full", {}); meta = item.get("mechanism_research", {}); print("canonical", meta.get("regime"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), item.get("status"))


if __name__ == "__main__":
    main()
