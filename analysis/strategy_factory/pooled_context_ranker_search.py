# -*- coding: utf-8 -*-
"""Research-only pooled context ranker for both directions.

The existing causal rankers fit a separate model for every symbol.  This
probe asks a narrower, falsifiable question: does a regime-level pooled model
generalise better when the same causal context is shared by BTC/ETH/SOL?  The
model and score threshold are fitted strictly before the final 219-day window;
the canonical evaluator is used for every reported result.

This module only writes a research artefact.  It cannot create a candidate,
shadow bundle, active config or live order.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
)
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "TRANSITION", "HIGH_VOL_TREND")
HORIZONS = (48, 96, 144)
QUANTILES = (0.60, 0.70, 0.80, 0.90)
COST_BPS = 20.0
VERSION = "pooled_context_ranker_v1"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    for name in BASE_FEATURES:
        result[name] = pd.to_numeric(frame.get(name, np.nan), errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    result["close_ema24_gap"] = close / pd.to_numeric(frame["ema24"], errors="coerce") - 1.0
    result["ema24_ema96_gap"] = pd.to_numeric(frame["ema24"], errors="coerce") / pd.to_numeric(frame["ema96"], errors="coerce") - 1.0
    result["range_ratio"] = result["range"] / result["range20_mean"].replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _target(frame: pd.DataFrame, horizon: int, side: str) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    close = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    signed = (close - entry) / entry * 10_000.0
    return (signed if side == "LONG" else -signed) - COST_BPS


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    positive = float(array[array > 0].sum())
    negative = float(-array[array < 0].sum())
    return {
        "trades": int(len(array)),
        "net_bps": float(array.sum()),
        "pf": float(positive / negative) if negative else None,
        "avg_bps": float(array.mean()),
    }


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int, side: str) -> list[float]:
    values: list[float] = []
    for timestamp in events:
        index = int(frame.index.get_loc(timestamp))
        if index + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[index + 1])
        close = float(frame["close"].iloc[index + int(horizon)])
        if not (np.isfinite(entry) and entry > 0 and np.isfinite(close)):
            continue
        signed = (close - entry) / entry * 10_000.0
        values.append((signed if side == "LONG" else -signed) - COST_BPS)
    return values


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _fit(model_name: str, x: pd.DataFrame, y: pd.Series, train_index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    medians = x.loc[train_index].median().fillna(0.0)
    if model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    elif model_name == "hgb":
        model = HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=8.0,
            random_state=20260907,
        )
    else:
        raise ValueError(f"unknown model: {model_name}")
    matrix = x.loc[train_index].fillna(medians).fillna(0.0)
    model.fit(matrix, y.loc[train_index].to_numpy(dtype=float))
    scores = pd.Series(model.predict(x.fillna(medians).fillna(0.0)), index=x.index, dtype=float)
    return scores, medians


def _profile(side: str, horizon: int, model_name: str) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"pooled_{side.lower()}_{model_name}_closed_next_open_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = 730, lockbox_days: int = 219, random_runs: int = 10, top_per_regime: int = 2) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    tables = {symbol: frames[symbol].attrs["_contract_regime_table"] for symbol in SYMBOLS}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=int(lockbox_days))
    feature_frames = {symbol: _features(frame) for symbol, frame in frames.items()}
    shortlist: dict[str, list[dict[str, Any]]] = {}
    results: list[dict[str, Any]] = []
    for side in ("LONG", "SHORT"):
        for regime in REGIMES:
            ranked: list[dict[str, Any]] = []
            for model_name in ("ridge", "hgb"):
                for horizon in HORIZONS:
                    pooled_x: list[pd.DataFrame] = []
                    pooled_y: list[pd.Series] = []
                    masks: dict[str, pd.Series] = {}
                    for symbol, frame in frames.items():
                        regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                        mask = regime_mask & (frame.index >= start) & (frame.index < split)
                        target = _target(frame, horizon, side)
                        mask &= target.notna()
                        masks[symbol] = regime_mask
                        pooled_x.append(feature_frames[symbol].loc[mask])
                        pooled_y.append(target.loc[mask])
                    if not pooled_x or sum(len(item) for item in pooled_x) < 120:
                        continue
                    # Symbols share timestamps, so a timestamp index would
                    # be non-unique in the pooled fit.  Training is a matrix
                    # operation; retain the per-symbol frame indexes only
                    # for the later event replay and use a fresh row index
                    # here.
                    x_train = pd.concat(pooled_x, axis=0, ignore_index=True)
                    y_train = pd.concat(pooled_y, axis=0, ignore_index=True)
                    train_index = x_train.index[y_train.notna()]
                    scores_by_symbol: dict[str, pd.Series] = {}
                    try:
                        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)) if model_name == "ridge" else HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=8.0, random_state=20260907)
                        medians = x_train.loc[train_index].median().fillna(0.0)
                        train_matrix = x_train.loc[train_index].fillna(medians).fillna(0.0)
                        model.fit(train_matrix, y_train.loc[train_index].to_numpy(dtype=float))
                        train_scores = pd.Series(model.predict(train_matrix), index=train_index, dtype=float)
                        for symbol, frame in frames.items():
                            scores_by_symbol[symbol] = pd.Series(model.predict(feature_frames[symbol].fillna(medians).fillna(0.0)), index=frame.index, dtype=float)
                    except (ValueError, TypeError):
                        continue
                    train_values: list[float] = []
                    choices: list[dict[str, Any]] = []
                    for quantile in QUANTILES:
                        threshold = float(train_scores.quantile(quantile))
                        for symbol, frame in frames.items():
                            signal = masks[symbol] & (scores_by_symbol[symbol] >= threshold) & (frame.index >= start) & (frame.index < end)
                            events = _events(frame, signal, horizon, start, end)
                            train_values.extend(_values(frame, [event for event in events if event < split], horizon, side))
                        choices.append({"quantile": float(quantile), "threshold": threshold, "train": _stats(train_values)})
                        train_values = []
                    eligible = [choice for choice in choices if choice["train"]["trades"] >= 20]
                    chosen = max(eligible or choices, key=lambda item: float(item["train"].get("net_bps") or -1e18))
                    ranked.append({"model": model_name, "horizon_bars": horizon, "quantile": chosen["quantile"], "threshold": chosen["threshold"], "train": chosen["train"], "scores": scores_by_symbol, "masks": masks, "choices": choices})
            ranked.sort(key=lambda item: (-float(item["train"].get("net_bps") or -1e18), int(item["horizon_bars"])))
            selected = ranked[: max(1, int(top_per_regime))]
            shortlist[f"{side}:{regime}"] = [{key: value for key, value in item.items() if key not in {"scores", "masks"}} for item in selected]
            for choice in selected:
                model_name = str(choice["model"])
                horizon = int(choice["horizon_bars"])
                signals: dict[str, pd.Series] = {}
                selected_by_symbol: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    mask = choice["masks"][symbol]
                    scores = choice["scores"][symbol]
                    signals[symbol] = mask & (scores >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)
                    selected_by_symbol[symbol] = {"quantile": choice["quantile"], "threshold": choice["threshold"]}
                spec = ExperimentSpec(
                    experiment_id=f"pooled_context_{side.lower()}_{regime}_{model_name}_h{horizon}",
                    candidate_id="POOLED_CONTEXT_RANKER",
                    candidate_version=VERSION,
                    sleeve="regime_long_short_research",
                    side=side,
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(side, horizon, model_name),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=canonical_hash({symbol: {"rows": len(frames[symbol]), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS}),
                    context_snapshot_id=canonical_hash({"features": list(feature_frames[SYMBOLS[0]].columns), "model": model_name, "pool": "regime"}),
                    recent_days=120,
                    holdout_days=int(lockbox_days),
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260907,
                    base_latency_bars=0,
                    latency_grid=(0, 1, 2, 4),
                )
                evaluation = evaluate_experiment(frames, signals, spec)
                evaluation["mechanism_research"] = {
                    "family": "pooled_context_ranker",
                    "side": side,
                    "regime": regime,
                    "model": model_name,
                    "horizon_bars": horizon,
                    "selection": "train_only_regime_pooled_score_quantile",
                    "selected_by_symbol": selected_by_symbol,
                    "target_bps": 70_000.0,
                    "target_is_not_acceptance_gate": True,
                }
                results.append(evaluation)
    return {
        "schema_version": VERSION,
        "report": "POOLED_CONTEXT_RANKER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "LONG_AND_SHORT",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "lockbox_days": int(lockbox_days), "regimes": list(REGIMES)},
        "search_policy": {"models": ["ridge", "hgb"], "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "selection": "train_only_regime_pooled_score_quantile", "no_promotion": True},
        "shortlist": shortlist,
        "canonical_validation": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--lockbox-days", type=int, default=219)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--top-per-regime", type=int, default=2)
    parser.add_argument("--save", default="analysis/reports/regime_mechanism_ls_730d_219d_v1_pooled_context_ranker.json")
    args = parser.parse_args()
    report = _jsonable(run(scope_days=max(180, args.scope_days), lockbox_days=max(1, args.lockbox_days), random_runs=max(10, args.random_runs), top_per_regime=max(1, args.top_per_regime)))
    report["report_hash"] = canonical_hash(report)
    path = ROOT / args.save
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in report["canonical_validation"]:
        pooled = result.get("pooled", {})
        meta = result.get("mechanism_research", {})
        print(meta.get("side"), meta.get("regime"), meta.get("model"), meta.get("horizon_bars"), "full", round(float(pooled.get("full", {}).get("net_return_bps") or 0.0), 1), "lock", round(float(pooled.get("holdout", {}).get("net_return_bps") or 0.0), 1), result.get("status"))
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
