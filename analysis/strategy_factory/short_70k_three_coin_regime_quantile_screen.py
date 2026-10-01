# -*- coding: utf-8 -*-
"""Train-only feature-quantile screen for three-coin SHORT regimes.

The mechanism and the candidate regime are declared first; at most one causal
context feature threshold is learned from the training slice.  The target is
70,000 net bps per regime, but it is a research objective rather than a gate.
This module only emits evidence and never promotes or writes runtime state.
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
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import _mechanisms, _prep  # noqa: E402
from analysis.strategy_factory.short_regime_scope import (  # noqa: E402
    SHORT_ACTIVE_REGIMES,
    SHORT_DECLARED_REGIMES,
    SHORT_EMPTY_SLOT_REGIMES,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 72, 96, 120, 144)
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)
FEATURES = (
    # Orthogonal context only: flow, positioning, volatility and cross-asset
    # state.  Redundant price oscillators are intentionally excluded.
    "flow_delta", "flow_z48", "large_delta_ratio_50k", "taker_buy_ratio",
    "oi_pct_6", "oi_pct_24", "funding_z_48", "atr_rank_240", "return24",
    "relative_strength_24", "peer_basket_return_24", "rvol20", "shock_ratio",
    "close_location",
)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
MIN_TRAIN = {"SIDEWAYS_LOWVOL": 20, "TRANSITION": 20, "SIDEWAYS_SHOCK": 5, "HIGH_VOL_TREND": 5}


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    split = start + (end - start) * 0.70
    return start, split, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_three_coin_quantile_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = float(values[values > 0.0].sum()); losses = float(-values[values < 0.0].sum())
    curve = np.cumsum(values); dd = np.maximum.accumulate(curve) - curve
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0.0).mean()), "max_dd_bps": float(dd.max()) if len(dd) else 0.0}


def _returns(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    if not events:
        return np.asarray([], dtype=float)
    positions = np.asarray([int(frame.index.get_loc(ts)) for ts in events], dtype=int)
    valid_positions = positions[(positions + int(horizon)) < len(frame)]
    if not len(valid_positions):
        return np.asarray([], dtype=float)
    entry = pd.to_numeric(frame["open"].iloc[valid_positions + 1], errors="coerce").to_numpy(dtype=float)
    exit_price = pd.to_numeric(frame["close"].iloc[valid_positions + int(horizon)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
    return ((entry[valid] - exit_price[valid]) / entry[valid] * 10000.0) - 20.0


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 3, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    regimes = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    mechanisms = _mechanisms(); mechanism_map = {m.name: m for m in mechanisms}
    event_rows: list[dict[str, Any]] = []
    # Event construction is independent of feature thresholds.  This avoids
    # a hidden full-sample selection loop and makes every quantile comparison
    # use the same non-overlapping event population.
    for symbol, frame in frames.items():
        for mechanism in mechanisms:
            base = mechanism.signal(frame).fillna(False).astype(bool)
            for regime in REGIMES:
                regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                signal = base & regime_mask & (frame.index >= start) & (frame.index < end)
                for horizon in HORIZONS:
                    events = non_overlapping_event_index(frame, signal, int(horizon))
                    for ts in events:
                        pos = int(frame.index.get_loc(ts))
                        if pos + int(horizon) >= len(frame):
                            continue
                        entry = float(frame["open"].iloc[pos + 1]); close = float(frame["close"].iloc[pos + int(horizon)])
                        if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(close):
                            continue
                        row: dict[str, Any] = {"symbol": symbol, "mechanism": mechanism.name, "regime": regime, "horizon_bars": int(horizon), "time": pd.Timestamp(ts), "ret": (entry - close) / entry * 10000.0 - 20.0}
                        for feature in FEATURES:
                            value = pd.to_numeric(frame[feature], errors="coerce") if feature in frame.columns else pd.Series(np.nan, index=frame.index)
                            item = value.iloc[pos]
                            row[feature] = float(item) if pd.notna(item) and np.isfinite(float(item)) else np.nan
                        event_rows.append(row)
    event_df = pd.DataFrame(event_rows)
    if event_df.empty:
        raise RuntimeError("no eligible events")
    event_df = event_df.sort_values("time").reset_index(drop=True)
    coarse_by_regime: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    for regime in REGIMES:
        base_df = event_df[event_df["regime"] == regime]
        for mechanism in mechanisms:
            for horizon in HORIZONS:
                subset = base_df[(base_df["mechanism"] == mechanism.name) & (base_df["horizon_bars"] == int(horizon))]
                train = subset[subset["time"] < split]
                hold = subset[subset["time"] >= split]
                if train.empty:
                    continue
                for feature in FEATURES:
                    numeric = pd.to_numeric(train[feature], errors="coerce").dropna()
                    if len(numeric) < MIN_TRAIN[regime]:
                        continue
                    for quantile in QUANTILES:
                        cut = float(numeric.quantile(float(quantile)))
                        for direction in ("le", "ge"):
                            train_mask = train[feature].le(cut) if direction == "le" else train[feature].ge(cut)
                            hold_mask = hold[feature].le(cut) if direction == "le" else hold[feature].ge(cut)
                            full_mask = subset[feature].le(cut) if direction == "le" else subset[feature].ge(cut)
                            tr = train.loc[train_mask, "ret"].to_numpy(dtype=float); ho = hold.loc[hold_mask, "ret"].to_numpy(dtype=float); fu = subset.loc[full_mask, "ret"].to_numpy(dtype=float)
                            train_stats = _stats(tr)
                            coarse_by_regime[regime].append({"regime": regime, "mechanism": mechanism.name, "horizon_bars": int(horizon), "feature": feature, "quantile": float(quantile), "cut": cut, "direction": direction, "train": train_stats, "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(train_stats["net_bps"]) if int(train_stats["trades"]) >= MIN_TRAIN[regime] else -1e18})
        # Keep a small deterministic shortlist per regime.  Retaining every
        # threshold candidate only inflates memory and is not evidence; the
        # top rows are the only ones sent to contract validation below.
        coarse_by_regime[regime] = sorted(coarse_by_regime[regime], key=lambda row: (-float(row["selection_score"]), row["mechanism"], row["feature"], row["direction"], int(row["horizon_bars"])))[:500]
    selected_by_regime: dict[str, list[dict[str, Any]]] = {}
    for regime, rows in coarse_by_regime.items():
        ranked = sorted(rows, key=lambda row: (-float(row["selection_score"]), row["mechanism"], row["feature"], row["direction"], int(row["horizon_bars"])))
        # The coarse screen forms a compact shortlist from a common event
        # population.  Rebuild each shortlisted signal *before* applying the
        # non-overlap rule: filtering a base event can expose the next signal,
        # so applying non-overlap before a threshold would disagree with the
        # canonical evaluator (and silently undercount trades).
        exact_rows: list[dict[str, Any]] = []
        for choice in ranked[:100]:
            mechanism = mechanism_map[choice["mechanism"]]
            horizon = int(choice["horizon_bars"])
            train_values: list[float] = []
            hold_values: list[float] = []
            full_values: list[float] = []
            for symbol, frame in frames.items():
                regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                base = mechanism.signal(frame).fillna(False).astype(bool)
                values = pd.to_numeric(frame[choice["feature"]], errors="coerce")
                threshold = values.le(float(choice["cut"])) if choice["direction"] == "le" else values.ge(float(choice["cut"]))
                signal = base & regime_mask & threshold & (frame.index >= start) & (frame.index < end)
                events = list(non_overlapping_event_index(frame, signal, horizon))
                train_events = [ts for ts in events if pd.Timestamp(ts) < split]
                hold_events = [ts for ts in events if pd.Timestamp(ts) >= split]
                train_values.extend(_returns(frame, train_events, horizon).tolist())
                hold_values.extend(_returns(frame, hold_events, horizon).tolist())
                full_values.extend(_returns(frame, events, horizon).tolist())
            updated = dict(choice)
            updated["screen_train"] = choice["train"]
            updated["screen_full"] = choice["full"]
            updated["screen_holdout"] = choice["holdout"]
            updated["train"] = _stats(np.asarray(train_values, dtype=float))
            updated["holdout"] = _stats(np.asarray(hold_values, dtype=float))
            updated["full"] = _stats(np.asarray(full_values, dtype=float))
            updated["selection_score"] = float(updated["train"]["net_bps"]) if int(updated["train"]["trades"]) >= MIN_TRAIN[regime] else -1e18
            exact_rows.append(updated)
        selected_by_regime[regime] = sorted(exact_rows, key=lambda row: (-float(row["selection_score"]), row["mechanism"], row["feature"], row["direction"], int(row["horizon_bars"])))[: max(1, int(top_per_regime))]

    data_snapshot = canonical_hash({symbol: {"rows": len(frames[symbol]), "start": frames[symbol].index.min().isoformat(), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS})
    context_snapshot = canonical_hash({"mechanisms": [m.name for m in mechanisms], "features": list(FEATURES), "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in SYMBOLS}})
    validations: list[dict[str, Any]] = []
    for regime, choices in selected_by_regime.items():
        for choice in choices:
            mechanism = mechanism_map[choice["mechanism"]]; feature = choice["feature"]; cut = float(choice["cut"]); direction = choice["direction"]; horizon = int(choice["horizon_bars"])
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                regime_mask = regimes[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                base = mechanism.signal(frame).fillna(False).astype(bool)
                values = pd.to_numeric(frame[feature], errors="coerce")
                threshold = values.le(cut) if direction == "le" else values.ge(cut)
                signals[symbol] = (base & regime_mask & threshold & (frame.index >= start) & (frame.index < end)).fillna(False).astype(bool)
            spec = ExperimentSpec(experiment_id=f"short_70k_three_coin_quantile_{regime.lower()}_{mechanism.name}_{feature}_{direction}_h{horizon}", candidate_id="SHORT_70K_THREE_COIN_REGIME_QUANTILE_RESEARCH", candidate_version="short_70k_three_coin_regime_quantile_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "three_coin_regime_quantile_screen", "mechanism": mechanism.name, "feature": feature, "quantile": choice["quantile"], "cut": cut, "direction": direction, "regime": regime, "horizon_bars": horizon, "selection": "pooled_train_only_single_context_threshold", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True, "overfit_caveat": "one feature threshold selected from train; independent control gates remain authoritative"}
            validations.append(result)

    return {"schema_version": "short_70k_three_coin_regime_quantile_screen_v1", "report": "SHORT_70K_THREE_COIN_REGIME_QUANTILE_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": [m.name for m in mechanisms], "features": list(FEATURES), "quantiles": list(QUANTILES), "horizons": list(HORIZONS), "selection": "pooled_train_only_single_feature_threshold", "target_bps_per_regime": TARGET_BPS, "min_train_trades": MIN_TRAIN, "no_promotion": True}, "event_count": int(len(event_df)), "coarse_count_by_regime": {regime: len(rows) for regime, rows in coarse_by_regime.items()}, "selected_by_regime": selected_by_regime, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target for each regime, not a pooled total"}, "report_hash": canonical_hash({"selected": selected_by_regime, "validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime")) for x in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--top-per-regime", type=int, default=3); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_regime_quantile_screen_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | events={report['event_count']}")
    for regime, rows in report["selected_by_regime"].items():
        for row in rows:
            print(regime, row["mechanism"], row["feature"], row["direction"], row["horizon_bars"], row["full"]["trades"], round(float(row["full"]["net_bps"] or 0.0), 1), "hold", round(float(row["holdout"]["net_bps"] or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}) if isinstance(result.get("pooled"), dict) else {}; meta = result.get("mechanism_research", {}); print("canonical", meta.get("regime"), meta.get("mechanism"), meta.get("feature"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
