# -*- coding: utf-8 -*-
"""Research-only Transition LONG rotation/reversal mechanism screen.

The mechanism is deliberately temporal: a symbol first becomes a weak/under-
owned laggard during a TRANSITION episode, then its peers/flow improve and the
symbol reclaims a local acceptance level.  This is not a candidate/bundle or
live writer.  All inputs at the signal candle are closed-candle values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.transition_episode_long_search import (  # noqa: E402
    SYMBOLS, _episodes, _load_frames, _prepare, _non_overlapping_positions,
)
from analysis.pipeline_contracts import canonical_hash  # noqa: E402

REPORT_VERSION = "transition_long_rotation_reversal_search_v1"
BASE_COST_BPS = 20.0
STRESS_EXTRA_BPS = 40.0
HORIZONS = (24, 48, 72, 96, 120, 192, 288, 432, 576)
WINDOWS = (6, 12, 24, 48)


def _stats(values: np.ndarray) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "max_dd_bps": 0.0, "win_rate": None}
    wins, losses = x[x > 0], x[x < 0]
    eq = np.cumsum(x)
    dd = np.maximum.accumulate(eq) - eq
    return {
        "trades": int(len(x)), "net_bps": float(x.sum()), "avg_bps": float(x.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
        "win_rate": float((x > 0).mean()),
    }


def _episode_entry_positions(frame: pd.DataFrame, condition: pd.Series, window: int) -> list[int]:
    v = condition.fillna(False).astype(bool).to_numpy()
    out: list[int] = []
    for start, end in _episodes(frame):
        stop = min(end, start + int(window) - 1)
        hits = np.flatnonzero(v[start : stop + 1])
        if len(hits):
            out.append(start + int(hits[0]))
    return out


def _returns(frame: pd.DataFrame, positions: list[int], horizon: int, cost: float) -> tuple[np.ndarray, pd.DatetimeIndex]:
    kept = [int(p) for p in positions if p + horizon < len(frame) and p + 1 < len(frame)]
    if not kept:
        return np.empty(0), pd.DatetimeIndex([], tz="UTC")
    idx = np.asarray(kept, dtype=int)
    op = frame["open"].to_numpy(dtype=float)[idx + 1]
    cp = frame["close"].to_numpy(dtype=float)[idx + horizon]
    return (cp - op) / op * 10000.0 - cost, frame.index[idx]


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    regime = f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index)
    f["transition"] = regime.eq("TRANSITION")
    # State before the trigger: target is weak while peers are not, and the
    # target has not yet reclaimed its short-term acceptance level.
    f["laggard"] = (
        f["transition"] & (f["return24"] <= -0.004)
        & (f["relative_strength_24"] <= -0.002)
        & (f["peer_basket_return_24"] >= -0.002)
    )
    f["underwater"] = f["laggard"].rolling(6, min_periods=3).max().shift(1).fillna(0).astype(bool)
    f["peer_turn"] = (
        (f["peer_basket_return_24"] > f["peer_basket_return_24"].shift(3))
        & (f["peer_basket_return_24"] >= -0.001)
    )
    f["relative_turn"] = f["relative_strength_24"] > f["relative_strength_24"].shift(3)
    f["flow_turn"] = f["flow_delta"] > f["flow_delta"].rolling(12, min_periods=6).median()
    f["accept_ema"] = (
        (f["close"] > f["ema24"]) & (f["close"].shift(1) <= f["ema24"].shift(1))
        & (f["close_location"] >= 0.55)
    )
    f["accept_mid"] = (
        (f["close"] > f["mid24_prev"]) & (f["close"].shift(1) <= f["mid24_prev"].shift(1))
        & (f["close_location"] >= 0.55)
    )
    f["accept_vwap"] = (
        (f["close"] > f["vwap24"]) & (f["close"].shift(1) <= f["vwap24"].shift(1))
        & (f["vwap24_slope"] >= 0.0) & (f["close_location"] >= 0.55)
    )
    f["positive_bar"] = (f["close"] > f["open"]) & (f["close"] > f["close"].shift(1))
    f["expansion"] = (f["range_ratio"] >= 1.0) & (f["rvol20"] >= 0.8) & (f["close_location"] >= 0.55)
    # Three pre-registered mechanisms differ in what confirms the turn.
    f["rotation_reclaim"] = f["underwater"] & f["peer_turn"] & f["relative_turn"] & f["accept_ema"] & f["positive_bar"]
    f["rotation_flow_reclaim"] = f["rotation_reclaim"] & f["flow_turn"] & (f["flow_delta"] >= -0.02) & (f["taker_buy_ratio"] >= 0.48)
    f["rotation_vwap_reclaim"] = f["underwater"] & f["peer_turn"] & f["relative_turn"] & f["accept_vwap"] & f["positive_bar"] & f["flow_turn"]
    f["flush_reversal"] = (
        f["transition"] & (f["low"] < f["low48_prev"]) & (f["close"] > f["low48_prev"])
        & (f["close_location"] >= 0.60) & f["positive_bar"]
        & (f["oi_pct_6"] <= 0.0) & f["peer_turn"] & f["relative_turn"]
    )
    return f


def run(scope_days: int = 1800) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _features(_prepare(frames[s])) for s in SYMBOLS}
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    mechanisms = {
        "rotation_reclaim": "Transition laggard persists, peers and relative strength turn, then EMA acceptance.",
        "rotation_flow_reclaim": "Same laggard rotation plus flow/taker confirmation.",
        "rotation_vwap_reclaim": "Laggard rotation plus rising VWAP reclaim and flow turn.",
        "flush_reversal": "Transition downside sweep/reclaim with OI contraction and peer/relative turn.",
    }
    rows: list[dict[str, Any]] = []
    for name, description in mechanisms.items():
        for window in WINDOWS:
            positions_by_symbol = {}
            for symbol, frame in frames.items():
                cond = frame[name]
                pos = [p for p in _episode_entry_positions(frame, cond, window) if start <= frame.index[p] <= end]
                positions_by_symbol[symbol] = pos
            for horizon in HORIZONS:
                values_all, times_all = [], []
                by_symbol = {}
                for symbol, frame in frames.items():
                    pos = _non_overlapping_positions(positions_by_symbol[symbol], horizon)
                    vals, times = _returns(frame, pos, horizon, BASE_COST_BPS)
                    stress, _ = _returns(frame, pos, horizon, BASE_COST_BPS + STRESS_EXTRA_BPS)
                    values_all.append(vals); times_all.append(times)
                    by_symbol[symbol] = {"signal_count": int(frame[name].sum()), "full": _stats(vals), "stress": _stats(stress)}
                vals = np.concatenate(values_all) if values_all else np.empty(0)
                times = times_all[0].append(times_all[1:]) if times_all else pd.DatetimeIndex([], tz="UTC")
                if len(times):
                    order = np.argsort(times.to_numpy()); vals, times = vals[order], times[order]
                train = vals[times < split] if len(vals) else vals
                hold = vals[times >= split] if len(vals) else vals
                recent = vals[times >= end - pd.Timedelta(days=120)] if len(vals) else vals
                rows.append({
                    "mechanism": name, "description": description, "entry_window_bars": window, "horizon_bars": horizon,
                    "full": _stats(vals), "train": _stats(train), "holdout": _stats(hold), "recent_120d": _stats(recent),
                    "stress": _stats(vals - STRESS_EXTRA_BPS if len(vals) else vals), "by_symbol": by_symbol,
                    "selection_score_train": float(train.sum()) if len(train) else -1e12,
                })
    ranked = sorted(rows, key=lambda r: (r["selection_score_train"], float(r["train"].get("pf") or -1e9)), reverse=True)
    return {
        "schema_version": REPORT_VERSION, "report": "TRANSITION_LONG_ROTATION_REVERSAL_SEARCH", "research_only": True,
        "strategy_candidate_generation": False, "live_promotion": False, "regime": "TRANSITION", "side": "LONG_ONLY",
        "symbols": list(SYMBOLS), "scope": {"scope_days": scope_days, "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()},
        "selection_policy": "pre-registered temporal mechanism; train-only ranking; holdout/recent descriptive; no promotion",
        "grid": {"mechanisms": list(mechanisms), "windows": list(WINDOWS), "horizons": list(HORIZONS), "base_cost_bps": BASE_COST_BPS, "stress_extra_bps": STRESS_EXTRA_BPS},
        "top_train": ranked[:100], "top_full": sorted(rows, key=lambda r: float(r["full"]["net_bps"]), reverse=True)[:100],
        "top_holdout": sorted(rows, key=lambda r: float(r["holdout"]["net_bps"]), reverse=True)[:100], "rows": rows,
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope-days", type=int, default=1800)
    p.add_argument("--save", default="analysis/reports/transition_long_rotation_reversal_search_1800d_20260902.json")
    args = p.parse_args()
    report = run(max(180, int(args.scope_days)))
    out = Path(args.save); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {out} rows={len(report['rows'])}")
    for r in report["top_train"][:20]:
        print(r["mechanism"], f"w{r['entry_window_bars']}", f"h{r['horizon_bars']}", "n", r["full"]["trades"], "full", round(r["full"]["net_bps"], 1), "dd", round(r["full"]["max_dd_bps"], 1), "train", round(r["train"]["net_bps"], 1), "hold", round(r["holdout"]["net_bps"], 1), "recent", round(r["recent_120d"]["net_bps"], 1))


if __name__ == "__main__":
    main()
