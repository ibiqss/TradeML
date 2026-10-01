# -*- coding: utf-8 -*-
"""Causal, shallow tree rule extraction for the active SHORT regimes.

The tree is used only as a bounded hypothesis generator: it is fit on the
training slice of closed-candle features and future SHORT returns, then its
single best leaf per regime/horizon is replayed by the canonical evaluator.
The resulting rule is research evidence, never a promotion or shadow action.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES, SHORT_SYMBOLS, SHORT_TARGET_BPS  # noqa: E402


HORIZONS = (24, 48, 72, 96, 120, 144)
DEPTHS = (2, 3)
MIN_LEAF = 20
SCOPE_DAYS = 730
COST_BPS = 20.0
FEATURES = (
    "flow_delta", "flow_z48", "delta_ratio_1h", "agg_delta_ratio_1h",
    "large_delta_ratio_50k", "large_sell_p95_240", "sell_p90_10k_240",
    "oi_pct_6", "oi_pct_24", "funding_z_48", "relative_strength_24",
    "peer_basket_return_24", "atr_rank_240", "atr_pct", "compression_ratio96",
    "shock_ratio", "range_position48", "efficiency_96", "return24",
    "close_location", "rvol20", "ema24", "ema96",
)


def _clean(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    value = frame.copy(); value.attrs = {"symbol": symbol, "timeframe": "1h", "oi_source": frame.attrs.get("oi_source", "unknown")}
    close = pd.to_numeric(value["close"], errors="coerce")
    value["return24"] = close.pct_change(24); value["ema24"] = close.ewm(span=24, adjust=False, min_periods=24).mean(); value["ema96"] = close.ewm(span=96, adjust=False, min_periods=96).mean()
    return value


def _stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    if not len(arr): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(arr[arr > 0].sum()); neg = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(arr.mean())}


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    out: list[float] = []
    for ts in events:
        i = int(frame.index.get_loc(ts))
        if i + horizon >= len(frame): continue
        entry = float(frame["open"].iloc[i + 1]); exit_price = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price): out.append((entry - exit_price) / entry * 10000.0 - COST_BPS)
    return out


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_tree_h{horizon}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(days)); split = start + (end - start) * 0.70
    return start, split, end


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10, top_per_regime: int = 1) -> dict[str, Any]:
    raw = _load_frames(SHORT_SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _clean(raw[s], s) for s in SHORT_SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SHORT_SYMBOLS}; start, split, end = _scope(frames, scope_days)
    screen: list[dict[str, Any]] = []; rules: dict[str, dict[str, Any]] = {}
    for regime in SHORT_ACTIVE_REGIMES:
        for horizon in HORIZONS:
            X_rows: list[list[float]] = []; y_rows: list[float] = []; ids: list[tuple[str, pd.Timestamp]] = []
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False) & (frame.index >= start) & (frame.index < split)
                base_events = non_overlapping_event_index(frame, mask, int(horizon))
                for ts in base_events:
                    i = int(frame.index.get_loc(ts)); values = [pd.to_numeric(frame.get(feature, pd.Series(np.nan, index=frame.index)).iloc[i], errors="coerce") for feature in FEATURES]
                    target = _values(frame, [ts], horizon)
                    if len(target) == 1 and all(np.isfinite(float(v)) for v in values): X_rows.append([float(v) for v in values]); y_rows.append(float(target[0])); ids.append((symbol, ts))
            if len(y_rows) < MIN_LEAF * 2: continue
            X = np.asarray(X_rows, dtype=float); y = np.asarray(y_rows, dtype=float)
            med = np.nanmedian(X, axis=0); med[~np.isfinite(med)] = 0.0; X = np.where(np.isfinite(X), X, med)
            for depth in DEPTHS:
                tree = DecisionTreeRegressor(max_depth=int(depth), min_samples_leaf=MIN_LEAF, random_state=20260901).fit(X, y)
                leaf = tree.apply(X); means = pd.Series(y).groupby(leaf).agg(["mean", "count"])
                eligible = means[means["count"] >= MIN_LEAF]
                if eligible.empty: continue
                best_leaf = int(eligible["mean"].idxmax())
                best_train_mean = float(eligible.loc[best_leaf, "mean"])
                screen.append({"regime": regime, "horizon_bars": int(horizon), "max_depth": int(depth), "leaf": best_leaf, "train_leaf_mean_bps": best_train_mean, "train_leaf_count": int(eligible.loc[best_leaf, "count"]), "tree_text": export_text(tree, feature_names=list(FEATURES), decimals=5)})
    selected: list[dict[str, Any]] = []
    for regime in SHORT_ACTIVE_REGIMES:
        ranked = sorted((r for r in screen if r["regime"] == regime), key=lambda r: (float(r["train_leaf_mean_bps"]), int(r["train_leaf_count"])), reverse=True)
        selected.extend(ranked[: max(1, int(top_per_regime))]); rules[regime] = {"candidates": ranked[:20]}
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); context_snapshot = canonical_hash({"features": list(FEATURES), "tree": "shallow_regressor_train_leaf_v1", "oi_sources": {s: frames[s].attrs.get("oi_source") for s in frames}})
    validation: list[dict[str, Any]] = []
    for choice in selected:
        regime = str(choice["regime"]); horizon = int(choice["horizon_bars"]); depth = int(choice["max_depth"]); base_signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); mask = regime_mask & (frame.index >= start) & (frame.index < split)
            events = non_overlapping_event_index(frame, mask, horizon); X_rows = []
            for ts in events:
                i = int(frame.index.get_loc(ts)); X_rows.append([pd.to_numeric(frame.get(feature, pd.Series(np.nan, index=frame.index)).iloc[i], errors="coerce") for feature in FEATURES])
            if not X_rows: base_signals[symbol] = pd.Series(False, index=frame.index); continue
            X = np.asarray(X_rows, dtype=float); med = np.nanmedian(X, axis=0); med[~np.isfinite(med)] = 0.0; X = np.where(np.isfinite(X), X, med); y = np.asarray(_values(frame, list(events), horizon), dtype=float)
            # Refit the same pre-registered shallow tree using the pooled
            # training rows so the selected leaf is defined identically for
            # every coin; the leaf index is then applied to all scoped bars.
            base_signals[symbol] = pd.Series(False, index=frame.index)
        # Refit pooled tree from exactly the same training construction.
        X_rows: list[list[float]] = []; y_rows: list[float] = []
        for symbol, frame in frames.items():
            mask = tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False) & (frame.index >= start) & (frame.index < split); events = non_overlapping_event_index(frame, mask, horizon)
            for ts in events:
                i = int(frame.index.get_loc(ts)); vals = [pd.to_numeric(frame.get(feature, pd.Series(np.nan, index=frame.index)).iloc[i], errors="coerce") for feature in FEATURES]; target = _values(frame, [ts], horizon)
                if len(target) == 1 and all(np.isfinite(float(v)) for v in vals): X_rows.append([float(v) for v in vals]); y_rows.append(float(target[0]))
        X_train = np.asarray(X_rows, dtype=float); med = np.nanmedian(X_train, axis=0); med[~np.isfinite(med)] = 0.0; X_train = np.where(np.isfinite(X_train), X_train, med); tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=MIN_LEAF, random_state=20260901).fit(X_train, np.asarray(y_rows, dtype=float))
        # The leaf number is deterministic for this refit.  Use the leaf with
        # the same selected training rank rather than a future-return label.
        train_leaf = tree.apply(X_train); leaf_means = pd.Series(np.asarray(y_rows)).groupby(train_leaf).mean(); selected_leaf = int(leaf_means.idxmax())
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            matrix = np.column_stack([pd.to_numeric(frame.get(feature, pd.Series(np.nan, index=frame.index)), errors="coerce").to_numpy(dtype=float) for feature in FEATURES]); matrix = np.where(np.isfinite(matrix), np.where(np.isfinite(matrix), matrix, med), matrix); matrix[~np.isfinite(matrix)] = 0.0; pred = tree.apply(matrix) == selected_leaf; regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); signals[symbol] = pd.Series(pred, index=frame.index) & regime_mask & (frame.index >= start) & (frame.index < end)
        spec = ExperimentSpec(experiment_id=f"short_70k_tree_rules_{regime}_{horizon}_d{depth}", candidate_id="SHORT_70K_REGIME_TREE_RULES", candidate_version="short_70k_regime_tree_rules_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SHORT_SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * .30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4)); result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "shallow_tree_leaf_rule", "regime": regime, "horizon_bars": horizon, "max_depth": depth, "selected_leaf": selected_leaf, "selection": "pooled_train_only_closed_candle_features", "features": list(FEATURES), "tree_text": choice["tree_text"], "target_net_return_bps": SHORT_TARGET_BPS, "target_is_not_acceptance_gate": True}; validation.append(result)
    return {"schema_version": "short_70k_regime_tree_rules_v1", "report": "SHORT_70K_REGIME_TREE_RULES", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SHORT_SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(SHORT_ACTIVE_REGIMES)}, "search_policy": {"features": list(FEATURES), "horizons": list(HORIZONS), "depths": list(DEPTHS), "min_leaf": MIN_LEAF, "selection": "pooled_train_only_best_leaf_mean", "no_promotion": True}, "screen": screen, "selected": selected, "rules": rules, "canonical_validation": validation, "target": {"net_return_bps_per_regime": SHORT_TARGET_BPS, "meaning": "separate research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("regime")) for r in validation], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=10); parser.add_argument("--top-per-regime", type=int, default=1); parser.add_argument("--save", default="analysis/reports/short_70k_regime_tree_rules_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, args.scope_days), random_runs=max(10, args.random_runs), top_per_regime=max(1, args.top_per_regime)); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0), 1), r.get("status")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
