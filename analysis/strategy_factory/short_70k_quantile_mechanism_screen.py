# -*- coding: utf-8 -*-
"""Train-quantile screen for independent SHORT price-action bases.

Unlike the frozen-core quantile study, this experiment starts from four
pre-registered causal price-action bases (range continuation, upper rejection,
trend pullback and shock acceptance).  A single context feature/quantile is
fit on the first 70% only, then the shortlist is contract-validated.  This is
an exploratory ceiling test, not a promotion path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZON = 48
COST_BPS = 20.0
TARGET_BPS = 70_000.0
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[(scoped.index < start) | (scoped.index > end), "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, split, end


def _bases() -> tuple[dict[str, Any], ...]:
    return (
        {"name": "lowvol_lower_continuation", "regime": "SIDEWAYS_LOWVOL", "description": "lower-half close below EMA24", "fn": lambda f: (f["range_position48"] <= 0.60) & (f["close"] < f["ema24"])},
        {"name": "lowvol_upper_rejection", "regime": "SIDEWAYS_LOWVOL", "description": "upper-range rejection below prior 48h high", "fn": lambda f: (f["range_position48"] >= 0.60) & (f["high"] > f["high48_prev"]) & (f["close"] < f["high48_prev"]) & (f["close_location"] <= 0.45)},
        {"name": "highvol_pullback_failure", "regime": "HIGH_VOL_TREND", "description": "downtrend EMA24 pullback rejection", "fn": lambda f: (f["ema24"] < f["ema96"]) & (f["high"] >= f["ema24"]) & (f["close"] < f["ema24"]) & (f["close_location"] <= 0.48)},
        {"name": "shock_floor_acceptance", "regime": "SIDEWAYS_SHOCK", "description": "expanded candle accepts below prior local floor", "fn": lambda f: (f["close"] < f["low20_prev"]) & (f["close_location"] <= 0.45)},
    )


def _features() -> tuple[str, ...]:
    return (
        "flow_delta", "flow_z48", "delta_ratio", "delta_ratio_1h", "agg_delta_ratio_1h",
        "large_delta_ratio_10k", "large_delta_ratio_50k", "taker_buy_ratio", "oi_pct_6", "oi_pct_24",
        "funding_rate", "funding_z_48", "atr_rank_240", "atr_pct", "z48", "efficiency_96",
        "return24", "range_position48", "relative_strength_24", "peer_basket_return_24", "rvol20",
        "compression_ratio96", "shock_ratio", "close_location",
    )


def _events(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    value = signal.reindex(frame.index).fillna(False).astype(bool)
    value &= frame.index >= start
    value &= frame.index <= end
    selected = non_overlapping_event_index(frame, value, HORIZON)
    return np.asarray([int(frame.index.get_loc(ts)) for ts in selected], dtype=int)


def _returns(frame: pd.DataFrame, events: np.ndarray) -> np.ndarray:
    if not len(events):
        return np.asarray([], dtype=float)
    entry = frame["open"].to_numpy(dtype=float)[events + 1]
    close = frame["close"].to_numpy(dtype=float)[events + HORIZON]
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - COST_BPS


def _stats(values: list[float] | np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
    wins = float(a[a > 0].sum()); losses = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((a > 0).mean())}


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_quantile_mechanism_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20, top_n: int = 20) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    bases = _bases(); features = _features()
    events: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        table = frame.attrs.get("_contract_regime_table")
        for base in bases:
            regime = table["regime_id"].reindex(frame.index).eq(base["regime"]).fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=frame.index)
            event_signal = regime & base["fn"](frame)
            for index in _events(frame, event_signal, scope_start, scope_end):
                if index + HORIZON >= len(frame):
                    continue
                entry = float(frame["open"].iloc[index]); close = float(frame["close"].iloc[index + HORIZON])
                if not np.isfinite(entry) or entry <= 0 or not np.isfinite(close):
                    continue
                row: dict[str, Any] = {"symbol": symbol, "base": base["name"], "time": frame.index[index], "index": index, "ret": (entry - close) / entry * 10000.0 - COST_BPS}
                for feature in features:
                    value = pd.to_numeric(frame[feature].iloc[index], errors="coerce")
                    row[feature] = float(value) if pd.notna(value) and np.isfinite(float(value)) else np.nan
                events.append(row)
    event_df = pd.DataFrame(events)
    if event_df.empty:
        raise RuntimeError("no eligible events")
    event_df = event_df.sort_values("time").reset_index(drop=True)
    train = event_df[event_df["time"] < split]
    hold = event_df[event_df["time"] >= split]
    coarse: list[dict[str, Any]] = []
    for base in bases:
        base_train = train[train["base"] == base["name"]]
        base_hold = hold[hold["base"] == base["name"]]
        base_full = event_df[event_df["base"] == base["name"]]
        for feature in features:
            values = base_train[feature].dropna()
            if len(values) < 30:
                continue
            for q in QUANTILES:
                cut = float(values.quantile(q))
                for direction in ("le", "ge"):
                    selector = (lambda df: df[feature] <= cut) if direction == "le" else (lambda df: df[feature] >= cut)
                    tr = base_train.loc[selector(base_train), "ret"].to_numpy(dtype=float)
                    ho = base_hold.loc[selector(base_hold), "ret"].to_numpy(dtype=float)
                    fu = base_full.loc[selector(base_full), "ret"].to_numpy(dtype=float)
                    train_stats = _stats(tr)
                    coarse.append({"base": base["name"], "regime": base["regime"], "feature": feature, "quantile": q, "cut": cut, "direction": direction, "train": train_stats, "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(train_stats["net_bps"] or -1e18) if int(train_stats["trades"] or 0) >= 20 else -1e18})
    selected = sorted(coarse, key=lambda item: float(item["selection_score"]), reverse=True)[: max(1, int(top_n))]
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "screen": "quantile_mechanism_v1"} for s, f in frames.items()})
    validation: list[dict[str, Any]] = []
    for row in selected:
        base = next(item for item in bases if item["name"] == row["base"])
        feature = str(row["feature"]); cut = float(row["cut"]); direction = str(row["direction"])
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            table = frame.attrs.get("_contract_regime_table")
            regime = table["regime_id"].reindex(frame.index).eq(base["regime"]).fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=frame.index)
            feature_values = pd.to_numeric(frame[feature], errors="coerce")
            signals[symbol] = (regime & base["fn"](frame) & (feature_values <= cut if direction == "le" else feature_values >= cut)).fillna(False).astype(bool)
        spec = ExperimentSpec(experiment_id=f"short_70k_quantile_{row['base']}_{feature}_{direction}_{row['quantile']}", candidate_id="SHORT_70K_QUANTILE_MECHANISM_RESEARCH", candidate_version="short_70k_quantile_mechanism_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=base["regime"], symbols=SYMBOLS, execution_profile=_profile(), exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "quantile_mechanism_screen", "base": row["base"], "regime": base["regime"], "feature": feature, "quantile": row["quantile"], "cut": cut, "direction": direction, "selection": "train_only_quantile_minimum_20_events", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
        validation.append(result)
    return {"schema_version": "short_70k_quantile_mechanism_screen_v1", "report": "SHORT_70K_QUANTILE_MECHANISM_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "search_policy": {"bases": [{"name": base["name"], "regime": base["regime"], "description": base["description"]} for base in bases], "features": list(features), "quantiles": list(QUANTILES), "horizon_bars": HORIZON, "selection": "train_only_net_bps_minimum_20_events", "cost_bps": COST_BPS, "no_promotion": True}, "event_count": int(len(event_df)), "coarse_count": len(coarse), "coarse_top": selected, "full_validation": validation, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--top-n", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_quantile_mechanism_screen_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n))); path = save_report(report, args.save); print(f"Saved: {path} | events={report['event_count']} coarse={report['coarse_count']}");
    for result in sorted(report["full_validation"], key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {}); mr = result.get("mechanism_research", {}); print(mr.get("base"), mr.get("feature"), mr.get("direction"), mr.get("quantile"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
