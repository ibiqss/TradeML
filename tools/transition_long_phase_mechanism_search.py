# -*- coding: utf-8 -*-
"""Phase-aware causal mechanism search for TRANSITION LONG.

Unlike the earlier ranker, this screen does not fit a return model.  It uses
fixed mechanism definitions and a causal transition phase (onset/early/mid/
late), emits one event per state, and reports non-overlapping fixed-horizon
returns on train, holdout and recent windows.  Results are research evidence
only and never create a strategy or bundle.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames

SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZONS = (24, 48, 72, 96, 120, 144)
COST_BPS = 20.0


def _state_entry(value: pd.Series) -> pd.Series:
    value = value.fillna(False).astype(bool)
    return value & ~value.shift(1).fillna(False)


def _transition_age(table: pd.DataFrame) -> pd.Series:
    age = np.zeros(len(table), dtype=np.int16)
    run = 0
    for i, is_transition in enumerate(table["regime_id"].eq(REGIME).to_numpy()):
        run = run + 1 if is_transition else 0
        age[i] = run
    return pd.Series(age, index=table.index)


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    table = frame.attrs["_contract_regime_table"]
    value["transition_age"] = _transition_age(table)
    value["transition_onset"] = value["transition_age"].eq(1)
    value["transition_early"] = value["transition_age"].between(1, 3)
    value["transition_first6"] = value["transition_age"].between(1, 6)
    value["transition_mid"] = value["transition_age"].between(4, 12)
    value["transition_late"] = value["transition_age"].ge(13)
    value["ema_gap"] = value["ema24"] / value["ema96"] - 1.0
    value["ema_slope6"] = value["ema24"].pct_change(6)
    value["ret3"] = value["close"].pct_change(3)
    value["ret6"] = value["close"].pct_change(6)
    value["ret12"] = value["close"].pct_change(12)
    value["vwap24"] = value["quote_volume"].rolling(24, min_periods=12).sum() / value["volume"].rolling(24, min_periods=12).sum()
    value["vwap48"] = value["quote_volume"].rolling(48, min_periods=24).sum() / value["volume"].rolling(48, min_periods=24).sum()
    value["vwap24_slope"] = value["vwap24"].pct_change(6)
    value["vwap48_slope"] = value["vwap48"].pct_change(6)
    value["range_ratio"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
    value["prior_break_level"] = value["high48_prev"]
    value["prev_breakout"] = value["close"].shift(1) > value["high48_prev"].shift(1)
    value["prev_break_level"] = value["high48_prev"].shift(1)
    value["retest_breakout"] = value["prev_breakout"] & (value["low"] <= value["prev_break_level"]) & (value["close"] > value["prev_break_level"]) & (value["close"] > value["close"].shift(1))
    value["close_above_vwap24"] = value["close"] > value["vwap24"]
    value["close_above_vwap48"] = value["close"] > value["vwap48"]
    return value


def _catalog(f: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    transition = f["transition_age"].gt(0)
    bull = (f["return24"] >= 0.0) & (f["ema_gap"] >= 0.0) & (f["peer_basket_return_24"] >= 0.0) & (f["relative_strength_24"] >= 0.0)
    strong_bull = (f["return24"] >= 0.005) & (f["ema_gap"] >= 0.002) & (f["peer_basket_return_24"] >= 0.0) & (f["relative_strength_24"] >= 0.0)
    support = (f["flow_delta"] >= 0.0) & (f["taker_buy_ratio"] >= 0.50)
    sponsorship = (f["flow_delta"] >= 0.0) & (f["oi_pct_6"] >= 0.0)
    leader = (f["relative_strength_24"] >= 0.0) & (f["relative_strength_24"] > f["relative_strength_24"].shift(1)) & (f["peer_basket_return_24"] >= 0.0)
    expansion = (f["range_ratio"] >= 1.10) & (f["rvol20"] >= 1.0) & (f["close_location"] >= 0.60)
    reclaim_ema = (f["low"] <= f["ema24"]) & (f["close"] > f["ema24"]) & (f["close_location"] >= 0.55)
    sweep = (f["low"] < f["low48_prev"]) & (f["close"] > f["low48_prev"]) & (f["close_location"] >= 0.60)
    breakout = (f["close"] > f["high48_prev"]) & (f["close_location"] >= 0.60)
    compression = (f["compression_ratio96"].shift(1) <= 1.0) & expansion
    neg_funding = (f["funding_z_48"] <= -0.5) & (f["return24"] <= 0.0) & reclaim_ema
    flow_reclaim = (f["flow_z48"] >= 0.0) & reclaim_ema & (f["close"] > f["close"].shift(1))
    vwap_reclaim = (f["close"] > f["vwap24"]) & (f["close"].shift(1) <= f["vwap24"].shift(1)) & (f["vwap24_slope"] >= 0.0) & (f["close_location"] >= 0.55)
    ema_reaccel = (f["ema_gap"] >= 0.0) & (f["ema_slope6"] > 0.0) & (f["close"] > f["ema24"]) & (f["ret6"] >= 0.0)
    candidates: dict[str, tuple[str, pd.Series]] = {
        "bull_acceptance": ("Bull transition state: positive slope/EMA/breadth/relative leadership.", bull),
        "strong_bull_acceptance": ("Stronger bull transition with minimum 24h return and EMA gap.", strong_bull),
        "breakout_acceptance": ("Closed break above prior 48h ceiling with strong close.", breakout & support),
        "breakout_sponsored": ("Breakout acceptance with non-negative flow and OI sponsorship.", breakout & sponsorship),
        "breakout_retest": ("Prior closed breakout is retested and reclaimed on the next state candle.", f["retest_breakout"] & support),
        "ema_pullback_reclaim": ("Bull transition pulls into EMA24 and reclaims with support.", bull & reclaim_ema & support),
        "sweep_reclaim": ("Downside sweep of balance floor is reclaimed with constructive participation.", sweep & support),
        "sweep_sponsored": ("Downside sweep/reclaim with flow and OI sponsorship.", sweep & sponsorship),
        "compression_expansion": ("Prior compression expands upward with volume and strong close.", bull & compression & support),
        "negative_funding_reclaim": ("Crowded negative-funding downswing reclaims EMA24.", neg_funding & support),
        "flow_reclaim": ("Flow recovers while price reclaims EMA24.", bull & flow_reclaim),
        "vwap_reclaim": ("Price accepts above rising anchored VWAP after a reclaim.", bull & vwap_reclaim),
        "leader_expansion": ("Peer-supported relative leader expands with volume.", leader & expansion & (f["close"] > f["ema12"])),
        "ema_reacceleration": ("EMA gap and slope re-accelerate with positive short momentum.", bull & ema_reaccel & support),
        "impulse_retest": ("Prior impulse breaks the range; current candle holds its body midpoint and advances.", bull & f["retest_breakout"] & expansion),
    }
    out: dict[str, tuple[str, pd.Series]] = {}
    phase_masks = {"all": transition, "onset": transition & f["transition_onset"], "early3": transition & f["transition_early"], "first6": transition & f["transition_first6"], "mid4_12": transition & f["transition_mid"], "late13p": transition & f["transition_late"]}
    for name, (description, signal) in candidates.items():
        for phase, phase_mask in phase_masks.items():
            out[f"{name}__{phase}"] = (f"{description} Phase={phase}.", _state_entry(signal & phase_mask))
    return out


def _values(frame: pd.DataFrame, positions: np.ndarray, horizon: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    positions = np.asarray(positions, dtype=int)
    positions = positions[(positions + 1 < len(frame)) & (positions + horizon < len(frame))]
    if not len(positions): return np.empty(0), pd.DatetimeIndex([], tz="UTC")
    op = frame["open"].to_numpy(dtype=float)[positions + 1]
    cp = frame["close"].to_numpy(dtype=float)[positions + horizon]
    values = (cp - op) / op * 10000.0 - COST_BPS
    return values, frame.index[positions]


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float); values = values[np.isfinite(values)]
    if not len(values): return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = values[values > 0]; losses = values[values < 0]; eq = np.cumsum(values); dd = np.maximum.accumulate(eq) - eq
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None, "win_rate": float((values > 0).mean()), "max_dd_bps": float(dd.max())}


def _evaluate(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    table = frame.attrs["_contract_regime_table"]
    signal = signal.fillna(False).astype(bool) & frame.index.to_series().between(start, end) & table["regime_id"].eq(REGIME)
    raw = np.flatnonzero(signal.to_numpy())
    pos = []
    last = -10**9
    for item in raw:
        if int(item) >= last + horizon:
            pos.append(int(item)); last = int(item)
    vals, times = _values(frame, np.asarray(pos), horizon)
    train = vals[times < split] if len(vals) else vals
    hold = vals[times >= split] if len(vals) else vals
    recent = vals[times >= end - pd.Timedelta(days=120)] if len(vals) else vals
    return {"full": _stats(vals), "train": _stats(train), "holdout": _stats(hold), "recent_120d": _stats(recent), "raw_signals": int(len(raw)), "eligible": int(len(pos))}


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(pd.Timestamp(frame.index.max()) for frame in frames.values()); start = end - pd.Timedelta(days=scope_days); split = end - pd.Timedelta(days=round(scope_days * 0.30))
    catalog = {symbol: _catalog(frames[symbol]) for symbol in SYMBOLS}
    rows: list[dict[str, Any]] = []
    for name in sorted(set.intersection(*(set(catalog[s]) for s in SYMBOLS))):
        for horizon in HORIZONS:
            blocks = {symbol: _evaluate(frames[symbol], catalog[symbol][name][1], horizon, start, split, end) for symbol in SYMBOLS}
            train_net = sum(float(x["train"].get("net_bps") or 0) for x in blocks.values()); hold_net = sum(float(x["holdout"].get("net_bps") or 0) for x in blocks.values()); full_net = sum(float(x["full"].get("net_bps") or 0) for x in blocks.values())
            rows.append({"rule": name, "description": catalog[SYMBOLS[0]][name][0], "horizon_bars": horizon, "full": {"trades": sum(int(x["full"].get("trades") or 0) for x in blocks.values()), "net_bps": full_net}, "train": {"trades": sum(int(x["train"].get("trades") or 0) for x in blocks.values()), "net_bps": train_net}, "holdout": {"trades": sum(int(x["holdout"].get("trades") or 0) for x in blocks.values()), "net_bps": hold_net}, "by_symbol": blocks, "score": train_net + hold_net})
    rows.sort(key=lambda x: x["score"], reverse=True)
    return {"schema_version": "transition_long_phase_mechanism_search_v1", "report": "TRANSITION_LONG_PHASE_MECHANISM_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "LONG_ONLY", "symbols": list(SYMBOLS), "scope": {"scope_days": scope_days, "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat(), "regime": REGIME}, "selection_policy": {"mechanisms": "fixed causal phase-aware catalog", "event_policy": "state-entry plus non-overlap horizon", "cost_bps": COST_BPS, "no_holdout_selection": True, "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True}, "rows": rows, "top_full": sorted(rows, key=lambda x: float(x["full"]["net_bps"]), reverse=True)[:100], "top_holdout": sorted(rows, key=lambda x: float(x["holdout"]["net_bps"]), reverse=True)[:100], "report_hash": canonical_hash(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--scope-days", type=int, default=730); parser.add_argument("--save", default="analysis/reports/transition_long_phase_mechanism_search_730d_20260902.json"); args = parser.parse_args()
    report = run(max(180, int(args.scope_days))); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} rows={len(report['rows'])}")
    for row in report["top_full"][:25]: print(row["rule"], row["horizon_bars"], row["full"]["trades"], round(float(row["full"]["net_bps"]),1), round(float(row["train"]["net_bps"]),1), round(float(row["holdout"]["net_bps"]),1))


if __name__ == "__main__": main()
