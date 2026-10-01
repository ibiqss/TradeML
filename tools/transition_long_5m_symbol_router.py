# -*- coding: utf-8 -*-
"""Train-only per-symbol router for TRANSITION LONG on 5m execution.

The 1h TRANSITION label is shifted to the first usable 5m candle by the
existing transition search.  This report selects one pre-registered 5m
mechanism per coin on the first 70% of the window and evaluates it on the
untouched tail.  It is deliberately separate from the 1h router because a
5m entry is a different execution contract.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transition_long_5m_search import (
    HORIZONS,
    SCOPE_DAYS,
    _add_features,
    _attach_cross_asset,
    _build_frame,
    _families,
    _non_overlapping,
    _read_symbol,
    _summary,
    _trade_values,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REPORT_VERSION = "transition_long_5m_symbol_router_v1"
ROUND_TRIP_COST_BPS = 20.0
STRESS_EXTRA_COST_BPS = 20.0


def _load(scope_days: int, data_dir: str, futures_dir: str) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    latest_1h = []
    latest_5m = []
    for symbol in SYMBOLS:
        d1 = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_1h.parquet", columns=["timestamp"])
        d5 = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_5m.parquet", columns=["timestamp"])
        latest_1h.append(pd.to_datetime(d1["timestamp"], utc=True).max())
        latest_5m.append(pd.to_datetime(d5["timestamp"], utc=True).max())
    end = min(min(latest_1h), min(latest_5m))
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=round(int(scope_days) * 0.30))
    raw = {s: _read_symbol(s, data_dir, end, scope_days, futures_dir) for s in SYMBOLS}
    frames = {s: _build_frame(value) for s, value in raw.items()}
    _attach_cross_asset(frames)
    _add_features(frames, data_dir)
    return frames, start, split, end


def _stats(values: np.ndarray) -> dict[str, Any]:
    return _summary(np.asarray(values, dtype=float))


def _entry_indices(signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    mask = signal.fillna(False).astype(bool) & signal.index.to_series().between(start, end)
    positions = _non_overlapping(mask, int(horizon))
    positions = positions[(positions + int(horizon) < len(signal)) & (positions + 1 < len(signal))]
    return positions


def _controls(frame: pd.DataFrame, signal: pd.Series, positions: np.ndarray, horizon: int, split: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    actual = _trade_values(frame, positions, horizon)
    times = frame.index[positions[: len(actual)]] if len(actual) else pd.DatetimeIndex([], tz="UTC")
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_positions = _non_overlapping(signal.shift(shift).fillna(False), horizon)
        shifted_positions = shifted_positions[(shifted_positions + horizon < len(frame)) & (shifted_positions + 1 < len(frame))]
        shifted[str(shift)] = _stats(_trade_values(frame, shifted_positions, horizon))
    allowed = frame["transition_ok"].fillna(False).to_numpy(dtype=bool)
    universe = np.flatnonzero(allowed)
    universe = universe[(universe + horizon < len(frame)) & (universe + 1 < len(frame))]
    rng = np.random.default_rng(20260902)
    random_totals: list[float] = []
    eligible_values = _trade_values(frame, universe, horizon)
    if len(actual) >= 2 and len(eligible_values) >= len(actual):
        for _ in range(300):
            random_totals.append(float(rng.choice(eligible_values, size=len(actual), replace=False).sum()))
    folds: list[dict[str, Any]] = []
    if len(actual) >= 6:
        edges = np.linspace(0, len(actual), 7, dtype=int)
        for i in range(6):
            folds.append({"fold": i + 1, **_stats(actual[edges[i]:edges[i + 1]])})
    mc_rate = None
    if len(actual) >= 5:
        terminal = rng.choice(actual, size=(1000, len(actual)), replace=True).sum(axis=1)
        mc_rate = float((terminal > 0).mean())
    return {
        "full": _stats(actual),
        "train": _stats(actual[times < split]) if len(actual) else _stats(actual),
        "recent_120d": _stats(actual[times >= end - pd.Timedelta(days=120)]) if len(actual) else _stats(actual),
        "holdout": _stats(actual[times >= split]) if len(actual) else _stats(actual),
        "stress": _stats(actual - STRESS_EXTRA_COST_BPS),
        "shifted": shifted,
        "random": {"runs": len(random_totals), "actual_total_bps": float(actual.sum()) if len(actual) else None, "p90_total_bps": float(np.percentile(random_totals, 90)) if random_totals else None, "beaten": bool(random_totals and actual.sum() > np.percentile(random_totals, 90))},
        "walk_forward": {"folds": folds, "positive_fold_count": int(sum((x.get("net_return_bps") or 0) > 0 for x in folds))},
        "monte_carlo": {"runs": 1000 if mc_rate is not None else 0, "terminal_positive_rate": mc_rate},
    }


def run(*, scope_days: int = SCOPE_DAYS, top_k: int = 1, min_train_trades: int = 10, data_dir: str = "data/historical", futures_dir: str = "data/futures_context") -> dict[str, Any]:
    frames, start, split, end = _load(scope_days, data_dir, futures_dir)
    specs = _families()
    # Feature expressions are the expensive part of this screen.  Evaluate
    # each pre-registered signal once per symbol and reuse it for every
    # horizon; selection remains horizon-specific because the non-overlap and
    # realised return calculations still run inside the loop below.
    signal_cache: dict[str, list[pd.Series]] = {
        symbol: [spec["signal"](frame).fillna(False).astype(bool) for spec in specs]
        for symbol, frame in frames.items()
    }
    results: list[dict[str, Any]] = []
    # A common horizon keeps the result comparable and executable as one
    # portfolio profile; family selection may differ per coin.
    for horizon in HORIZONS:
        cache: dict[tuple[str, int], dict[str, Any]] = {}
        selected_by_symbol: dict[str, Any] = {}
        pooled_positions: dict[str, np.ndarray] = {}
        pooled_signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            ranking: list[dict[str, Any]] = []
            for i, spec in enumerate(specs):
                key = (symbol, i)
                signal = signal_cache[symbol][i]
                pos = _entry_indices(signal, horizon, start, end)
                vals = _trade_values(frame, pos, horizon)
                times = frame.index[pos[: len(vals)]] if len(vals) else pd.DatetimeIndex([], tz="UTC")
                train_vals = vals[times < split] if len(vals) else np.empty(0, dtype=float)
                ranking.append({"spec_index": i, "family": spec["family"], "params": spec["params"], "train": _stats(train_vals), "full": _stats(vals), "train_score_net_bps": float(train_vals.sum()) if len(train_vals) else -math.inf})
                cache[key] = {"signal": signal, "positions": pos}
            eligible = [item for item in ranking if int(item["train"].get("trade_count") or 0) >= int(min_train_trades)]
            ordered = sorted(eligible or ranking, key=lambda item: (-float(item["train_score_net_bps"]), int(item["spec_index"])))
            chosen = ordered[: max(1, int(top_k))]
            union = pd.Series(False, index=frame.index)
            for item in chosen:
                union |= cache[(symbol, int(item["spec_index"]))]["signal"]
            pos = _entry_indices(union, horizon, start, end)
            pooled_signals[symbol] = union
            pooled_positions[symbol] = pos
            selected_by_symbol[symbol] = {"selected": [{"family": item["family"], "params": item["params"], "spec_index": item["spec_index"], "train_score_net_bps": item["train_score_net_bps"], "train_trades": item["train"].get("trade_count")} for item in chosen], "ranking": ordered[:20], "controls": _controls(frame, union, pos, horizon, split, end)}
        pooled_values = []
        pooled_times = []
        for symbol, frame in frames.items():
            vals = _trade_values(frame, pooled_positions[symbol], horizon)
            pooled_values.append(vals)
            pooled_times.append(frame.index[pooled_positions[symbol][: len(vals)]] if len(vals) else pd.DatetimeIndex([], tz="UTC"))
        values = np.concatenate(pooled_values) if pooled_values else np.empty(0, dtype=float)
        times = pooled_times[0].append(pooled_times[1:]) if pooled_times else pd.DatetimeIndex([], tz="UTC")
        if len(times):
            order = np.argsort(times.to_numpy()); values, times = values[order], times[order]
        train = values[times < split] if len(values) else np.empty(0, dtype=float)
        hold = values[times >= split] if len(values) else np.empty(0, dtype=float)
        recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else np.empty(0, dtype=float)
        shifted_pass = all(bool(item["controls"]["random"].get("beaten")) for item in selected_by_symbol.values())
        results.append({"horizon_bars": horizon, "full": _stats(values), "train": _stats(train), "holdout": _stats(hold), "recent_120d": _stats(recent), "stress": _stats(values - STRESS_EXTRA_COST_BPS), "random_by_symbol": {symbol: item["controls"]["random"] for symbol, item in selected_by_symbol.items()}, "shifted_by_symbol": {symbol: item["controls"]["shifted"] for symbol, item in selected_by_symbol.items()}, "walk_forward_by_symbol": {symbol: item["controls"]["walk_forward"] for symbol, item in selected_by_symbol.items()}, "monte_carlo_by_symbol": {symbol: item["controls"]["monte_carlo"] for symbol, item in selected_by_symbol.items()}, "selected_by_symbol": selected_by_symbol, "controls_summary": {"random_all_symbols_beaten": shifted_pass}, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True})
    ranked = sorted(results, key=lambda x: float(x["full"].get("net_return_bps") or -math.inf), reverse=True)
    return {"schema_version": REPORT_VERSION, "report": "TRANSITION_LONG_5M_SYMBOL_ROUTER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "LONG_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "5m", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime_label": "TRANSITION_1H"}, "selection_policy": {"mode": "train_only_per_symbol", "top_k": int(top_k), "min_train_trades": int(min_train_trades), "horizons": list(HORIZONS), "no_holdout_selection": True}, "results": results, "top_results": ranked, "report_hash": __import__("hashlib").sha256(json.dumps({"scope": str(start), "results": [{"h": x["horizon_bars"], "full": x["full"], "holdout": x["holdout"]} for x in results]}, sort_keys=True, default=str).encode()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--min-train-trades", type=int, default=10)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/transition_long_5m_symbol_router_730d_20260902.json")
    args = parser.parse_args()
    report = run(scope_days=max(180, int(args.scope_days)), top_k=max(1, int(args.top_k)), min_train_trades=max(1, int(args.min_train_trades)), data_dir=args.data_dir, futures_dir=args.futures_dir)
    path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path} | results={len(report['results'])}")
    for item in report["top_results"]:
        print(item["horizon_bars"], item["full"].get("trade_count"), round(float(item["full"].get("net_return_bps") or 0), 1), round(float(item["full"].get("pf") or 0), 2), round(float(item["recent_120d"].get("net_return_bps") or 0), 1), round(float(item["holdout"].get("net_return_bps") or 0), 1), item["controls_summary"])


if __name__ == "__main__":
    main()
