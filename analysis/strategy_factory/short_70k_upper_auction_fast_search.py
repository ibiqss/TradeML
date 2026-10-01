# -*- coding: utf-8 -*-
"""Pre-registered failed-auction/absorption SHORT mechanism screen.

The mechanism is intentionally independent of the frozen downside-impulse
family: price must be in an upper-tail/upper-range location, buyers must show
up in flow or positioning, and the closed candle must reject/lose acceptance.
The coarse ranking is NumPy based and train-only; only a bounded shortlist is
sent through the canonical evaluator.  This module never promotes a strategy
or writes runtime configuration.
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "ALL_CONTEXT")
HORIZONS = (24, 48, 72, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0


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


def _prepare(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.copy()
        value["range_expansion20"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
        value["flow_change3"] = value["flow_delta"].diff(3)
        value["taker_change3"] = value["taker_buy_ratio"].diff(3)
        value["oi_change3"] = value["oi_pct_6"].diff(3)
        value["z48_change3"] = value["z48"].diff(3)
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = "1h"
        out[symbol] = value
    return out


def _atoms() -> tuple[dict[str, tuple[tuple[str, str, Any], ...]], tuple[tuple[str, str, Any], ...], tuple[tuple[str, str, Any], ...]]:
    # Each atom is causal and evaluated on the closed signal candle.  The
    # names/descriptions are stored in the report for auditability.
    structures = (
        ("upper_tail_z1", "z-score upper tail with upper-half location", lambda f: (f["z48"] >= 1.0) & (f["range_position48"] >= 0.60)),
        ("upper_tail_z15", "stronger z-score upper tail", lambda f: (f["z48"] >= 1.5) & (f["range_position48"] >= 0.60)),
        ("sweep20_reject", "20-hour high sweep rejected below prior high", lambda f: (f["high"] > f["high20_prev"]) & (f["close"] < f["high20_prev"]) & (f["close_location"] <= 0.45)),
        ("sweep48_reject", "48-hour high sweep rejected below prior high", lambda f: (f["high"] > f["high48_prev"]) & (f["close"] < f["high48_prev"]) & (f["close_location"] <= 0.45)),
        ("upper_ema_failure", "upper-half extension loses EMA12 on close", lambda f: (f["range_position48"] >= 0.60) & (f["close"] < f["ema12"]) & (f["z48"] >= 0.75)),
        ("mid48_rejection", "upper location closes back below prior range midpoint", lambda f: (f["range_position48"] >= 0.60) & (f["close"] < f["mid48_prev"]) & (f["close_location"] <= 0.45)),
    )
    pressures = (
        ("aggressive_buy", "taker buyers dominate while flow is positive", lambda f: (f["taker_buy_ratio"] >= 0.52) & (f["flow_delta"] >= 0.01)),
        ("strong_aggressive_buy", "strong taker buying and positive flow", lambda f: (f["taker_buy_ratio"] >= 0.55) & (f["flow_delta"] >= 0.02)),
        ("oi_build", "open interest builds into the upper extension", lambda f: f["oi_pct_6"] >= 0.005),
        ("oi_build_funding", "OI build with non-negative funding pressure", lambda f: (f["oi_pct_6"] >= 0.005) & (f["funding_z_48"] >= 0.0)),
        ("large_buy_tail", "large buyer quote flow is in its upper tail", lambda f: f["agg_large_buy_quote_50k"] > f["large_buy_p95_240"]),
        ("flow_rollover", "positive flow/taker impulse rolls over", lambda f: (f["flow_delta"] >= 0.0) & (f["flow_change3"] < 0.0) & (f["taker_change3"] <= 0.0)),
    )
    confirmations = (
        ("weak_close", "close is in the lower half of the candle", lambda f: f["close_location"] <= 0.45),
        ("range_expand", "failed auction has expanded range and participation", lambda f: (f["range_expansion20"] >= 1.05) & (f["rvol20"] >= 1.0)),
        ("peer_not_rising", "peer basket is not rising", lambda f: f["peer_basket_return_24"] <= 0.0),
        ("relative_rollover", "coin relative strength rolls over", lambda f: (f["relative_strength_24"] >= 0.0) & (f["relative_strength_24"].diff(3) < 0.0)),
        ("below_ema24", "close loses the short trend anchor", lambda f: f["close"] < f["ema24"]),
        ("z_rollover", "upper z-score rolls over", lambda f: (f["z48"] >= 0.75) & (f["z48_change3"] < 0.0)),
    )
    return {
        "SIDEWAYS_LOWVOL": structures,
        "SIDEWAYS_SHOCK": (structures[2], structures[3], structures[5]),
        "HIGH_VOL_TREND": (structures[2], structures[3], structures[4]),
        "ALL_CONTEXT": structures,
    }, pressures, confirmations


def _events(mask: np.ndarray, horizon: int, frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    in_scope = np.asarray((frame.index >= start) & (frame.index <= end), dtype=bool)
    positions = np.flatnonzero(mask & in_scope)
    positions = positions[positions <= len(frame) - int(horizon) - 1]
    kept: list[int] = []
    last_exit = -1
    for position in positions.tolist():
        if int(position) <= last_exit:
            continue
        kept.append(int(position))
        last_exit = int(position) + int(horizon)
    return np.asarray(kept, dtype=int)


def _returns(frame: pd.DataFrame, events: np.ndarray, horizon: int) -> np.ndarray:
    if not len(events):
        return np.asarray([], dtype=float)
    entry = frame["open"].to_numpy(dtype=float)[events + 1]
    close = frame["close"].to_numpy(dtype=float)[events + int(horizon)]
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - COST_BPS


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
    wins = float(values[values > 0].sum()); losses = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0).mean())}


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_upper_auction_fast_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20, top_n: int = 20) -> dict[str, Any]:
    frames = _prepare(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, split, scope_end = _scope(frames, scope_days)
    structures_by_regime, pressures, confirmations = _atoms()
    masks: dict[tuple[str, str], np.ndarray] = {}
    regimes: dict[tuple[str, str], np.ndarray] = {}
    for symbol, frame in frames.items():
        for atoms in structures_by_regime.values():
            for name, _description, fn in atoms:
                if (symbol, name) not in masks:
                    masks[(symbol, name)] = fn(frame).fillna(False).to_numpy(dtype=bool)
        for name, _description, fn in (*pressures, *confirmations):
            masks[(symbol, name)] = fn(frame).fillna(False).to_numpy(dtype=bool)
        table = frame.attrs.get("_contract_regime_table")
        for regime in REGIMES:
            if regime == "ALL_CONTEXT":
                regime_mask = np.ones(len(frame), dtype=bool)
            elif isinstance(table, pd.DataFrame):
                regime_mask = table["regime_id"].reindex(frame.index).eq(regime).fillna(False).to_numpy(dtype=bool).copy()
            else:
                regime_mask = np.zeros(len(frame), dtype=bool)
            regimes[(symbol, regime)] = regime_mask

    coarse: list[dict[str, Any]] = []
    for regime in REGIMES:
        for structure in structures_by_regime[regime]:
            for pressure in pressures:
                for confirmation in confirmations:
                    for horizon in HORIZONS:
                        train_values: list[float] = []; hold_values: list[float] = []; counts: dict[str, int] = {}
                        for symbol, frame in frames.items():
                            mask = regimes[(symbol, regime)] & masks[(symbol, structure[0])] & masks[(symbol, pressure[0])] & masks[(symbol, confirmation[0])]
                            events = _events(mask, horizon, frame, scope_start, scope_end)
                            counts[symbol] = int(len(events))
                            event_times = frame.index[events]
                            train_events = events[event_times < split]
                            hold_events = events[event_times >= split]
                            train_values.extend(_returns(frame, train_events, horizon).tolist())
                            hold_values.extend(_returns(frame, hold_events, horizon).tolist())
                        train = _stats(np.asarray(train_values, dtype=float)); hold = _stats(np.asarray(hold_values, dtype=float)); full = _stats(np.asarray(train_values + hold_values, dtype=float))
                        score = float(train["net_bps"] or -1e18) if int(train["trades"] or 0) >= 20 else -1e18
                        coarse.append({"regime": regime, "structure": structure[0], "pressure": pressure[0], "confirmation": confirmation[0], "description": " + ".join((structure[1], pressure[1], confirmation[1])), "horizon_bars": int(horizon), "counts": counts, "train": train, "holdout": hold, "full": full, "train_score": score})
    selected = sorted(coarse, key=lambda item: float(item["train_score"]), reverse=True)[: max(1, int(top_n))]
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "screen": "upper_auction_fast_v1"} for s, f in frames.items()})
    validation: list[dict[str, Any]] = []
    for row in selected:
        regime = str(row["regime"]); horizon = int(row["horizon_bars"])
        signals = {symbol: pd.Series(regimes[(symbol, regime)] & masks[(symbol, row["structure"])] & masks[(symbol, row["pressure"])] & masks[(symbol, row["confirmation"])], index=frames[symbol].index) for symbol in SYMBOLS}
        spec = ExperimentSpec(experiment_id=f"short_70k_upper_auction_{regime}_{row['structure']}_{row['pressure']}_{row['confirmation']}_h{horizon}", candidate_id="SHORT_70K_UPPER_AUCTION_FAST_RESEARCH", candidate_version="short_70k_upper_auction_fast_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "upper_auction_absorption", "regime": regime, "structure": row["structure"], "pressure": row["pressure"], "confirmation": row["confirmation"], "description": row["description"], "horizon_bars": horizon, "selection": "train_only_numpy_screen_minimum_20_train_events", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
        validation.append(result)
    return {"schema_version": "short_70k_upper_auction_fast_search_v1", "report": "SHORT_70K_UPPER_AUCTION_FAST_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "search_policy": {"regimes": list(REGIMES), "horizons": list(HORIZONS), "selection": "train_only_net_bps_minimum_20_events", "cost_bps": COST_BPS, "no_promotion": True}, "coarse_count": len(coarse), "coarse_top": selected, "full_validation": validation, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "report_hash": canonical_hash({"coarse_top": selected, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--top-n", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_upper_auction_fast_search_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n))); path = save_report(report, args.save); print(f"Saved: {path} | coarse={report['coarse_count']} selected={len(report['full_validation'])}");
    for result in sorted(report["full_validation"], key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {}); mr = result.get("mechanism_research", {}); print(mr.get("regime"), mr.get("structure"), mr.get("pressure"), mr.get("confirmation"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
