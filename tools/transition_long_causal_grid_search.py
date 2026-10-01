# -*- coding: utf-8 -*-
"""Pre-registered causal mechanism grid for TRANSITION LONG.

Discovery only: the grid does not fit a return model and cannot create a
candidate, bundle, shadow config, or live config.  Parameters are declared in
small neighborhoods around economically interpretable mechanisms; ranking is
by the chronological training segment only.  Holdout/recent results are
reported for later validation and are never used for selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from tools.transition_episode_long_search import (  # noqa: E402
    SYMBOLS,
    _episodes,
    _episode_positions,
    _load_frames,
    _non_overlapping_positions,
    _prepare,
    _returns,
)


REPORT_VERSION = "transition_long_causal_grid_search_v1"
REGIME = "TRANSITION"
BASE_COST_BPS = 20.0
STRESS_COST_BPS = 40.0
WINDOWS = (6, 12, 24)
HORIZONS = (576, 720, 960, 1200, 1440)


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "max_dd_bps": 0.0, "win_rate": None}
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values)
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "avg_bps": float(values.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_dd_bps": float(drawdown.max()) if len(drawdown) else 0.0,
        "win_rate": float((values > 0).mean()),
    }


def _episode_positions_cached(
    episodes: list[tuple[int, int]],
    condition: pd.Series,
    frame_index: pd.DatetimeIndex,
    window: int,
) -> list[int]:
    """First condition hit per episode without rescanning the full frame."""

    values = condition.fillna(False).astype(bool).to_numpy()
    positions: list[int] = []
    for start, end in episodes:
        stop = min(end, start + int(window) - 1)
        hits = np.flatnonzero(values[start : stop + 1])
        if len(hits):
            positions.append(start + int(hits[0]))
    return positions


def _families() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.Series], dict[str, Any]]]:
    out: list[tuple[str, str, Callable[[pd.DataFrame], pd.Series], dict[str, Any]]] = []

    for rr in (1.0, 1.10, 1.20):
        for rv in (0.8, 1.0, 1.2):
            for cl in (0.55, 0.60):
                for flow in (-0.02, 0.0):
                    for oi in (-0.01, 0.0):
                        params = {"range_ratio_min": rr, "rvol20_min": rv, "close_location_min": cl, "flow_delta_min": flow, "oi_pct_6_min": oi, "context": "breakout_acceptance_with_oi_sponsorship"}
                        def signal(f: pd.DataFrame, rr=rr, rv=rv, cl=cl, flow=flow, oi=oi) -> pd.Series:
                            return ((f["close"] > f["high48_prev"]) & (f["close_location"] >= cl) & (f["range_ratio"] >= rr) & (f["rvol20"] >= rv) & (f["flow_delta"] >= flow) & (f["oi_pct_6"] >= oi) & (f["peer_basket_return_24"] >= 0.0))
                        out.append(("breakout_sponsored", "range breakout accepted with positive flow/OI and peer support", signal, params))

    for rr in (1.0, 1.10, 1.20):
        for cl in (0.55, 0.60, 0.70):
            for funding in (-0.5, 0.0, 0.5):
                params = {"range_ratio_min": rr, "close_location_min": cl, "funding_z_48_max": funding, "context": "breakout_short_covering"}
                def signal(f: pd.DataFrame, rr=rr, cl=cl, funding=funding) -> pd.Series:
                    return ((f["close"] > f["high48_prev"]) & (f["close_location"] >= cl) & (f["range_ratio"] >= rr) & (f["rvol20"] >= 1.0) & (f["flow_delta"] >= 0.0) & (f["oi_pct_6"] <= 0.0) & (f["funding_z_48"] <= funding) & (f["peer_basket_return_24"] >= 0.0))
                out.append(("breakout_short_cover", "range breakout with flow but falling OI and non-positive funding", signal, params))

    for oi in (-0.02, -0.01, 0.0):
        for flow in (-0.02, 0.0, 0.02):
            for peer in (-0.005, 0.0, 0.005):
                params = {"oi_pct_6_max": oi, "flow_delta_min": flow, "peer_return_min": peer, "context": "sweep_reclaim_with_oi_capitulation"}
                def signal(f: pd.DataFrame, oi=oi, flow=flow, peer=peer) -> pd.Series:
                    return ((f["low"] < f["low48_prev"]) & (f["close"] > f["low48_prev"]) & (f["close_location"] >= 0.60) & (f["close"] > f["close"].shift(1)) & (f["oi_pct_6"] <= oi) & (f["flow_delta"] >= flow) & (f["peer_basket_return_24"] >= peer))
                out.append(("sweep_reclaim", "downside liquidity sweep reclaimed with OI/flow confirmation", signal, params))

    for gap in (0.0, 0.001, 0.002):
        for slope in (0.0, 0.0005, 0.001):
            for ret in (0.0, 0.002):
                for flow in (0.0, 0.02):
                    params = {"ema_gap_min": gap, "ema_slope6_min": slope, "ret6_min": ret, "flow_delta_min": flow, "context": "ema_reacceleration_with_support"}
                    def signal(f: pd.DataFrame, gap=gap, slope=slope, ret=ret, flow=flow) -> pd.Series:
                        return ((f["return24"] >= 0.0) & (f["ema_gap"] >= gap) & (f["ema_slope6"] >= slope) & (f["ret6"] >= ret) & (f["close"] > f["ema24"]) & (f["flow_delta"] >= flow) & (f["taker_buy_ratio"] >= 0.50) & (f["peer_basket_return_24"] >= 0.0))
                    out.append(("ema_reacceleration", "positive EMA gap/slope and short momentum with participation", signal, params))

    for slope in (0.0, 0.0005, 0.001):
        for peer in (-0.005, 0.0, 0.005):
            for flow in (-0.02, 0.0, 0.02):
                params = {"vwap24_slope_min": slope, "peer_return_min": peer, "flow_delta_min": flow, "context": "vwap_reclaim_with_relative_strength"}
                def signal(f: pd.DataFrame, slope=slope, peer=peer, flow=flow) -> pd.Series:
                    vwap = f["vwap24"]
                    return ((f["close"] > vwap) & (f["close"].shift(1) <= vwap.shift(1)) & (vwap.pct_change(6) >= slope) & (f["flow_delta"] >= flow) & (f["peer_basket_return_24"] >= peer) & (f["relative_strength_24"] >= 0.0))
                out.append(("vwap_reclaim", "rising VWAP reclaim with peer and flow support", signal, params))

    return out


def run(scope_days: int = 1800) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    families = _families()
    episodes_by_symbol = {symbol: _episodes(frames[symbol]) for symbol in SYMBOLS}
    rows: list[dict[str, Any]] = []
    for family_index, (family, description, signal_fn, params) in enumerate(families):
        signals = {symbol: signal_fn(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        for window in WINDOWS:
            for horizon in HORIZONS:
                pooled_values: list[np.ndarray] = []
                pooled_times: list[pd.DatetimeIndex] = []
                by_symbol: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    positions = [p for p in _episode_positions_cached(episodes_by_symbol[symbol], signals[symbol], frame.index, window) if start <= frame.index[p] <= end]
                    positions = _non_overlapping_positions(positions, horizon)
                    values, times = _returns(frame, positions, horizon, BASE_COST_BPS)
                    stress, _ = _returns(frame, positions, horizon, BASE_COST_BPS + STRESS_COST_BPS)
                    pooled_values.append(values)
                    pooled_times.append(times)
                    by_symbol[symbol] = {"raw_signals": int(signals[symbol].sum()), "trades": _stats(values), "stress": _stats(stress)}
                values = np.concatenate(pooled_values) if pooled_values else np.empty(0)
                times = pooled_times[0].append(pooled_times[1:]) if pooled_times else pd.DatetimeIndex([], tz="UTC")
                if len(times):
                    order = np.argsort(times.to_numpy())
                    values, times = values[order], times[order]
                train = values[times < split] if len(values) else values
                holdout = values[times >= split] if len(values) else values
                recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else values
                stress_values = values - STRESS_COST_BPS if len(values) else values
                rows.append({
                    "family": family,
                    "description": description,
                    "params": params,
                    "entry_window_bars": window,
                    "horizon_bars": horizon,
                    "full": _stats(values),
                    "train": _stats(train),
                    "holdout": _stats(holdout),
                    "recent_120d": _stats(recent),
                    "stress": _stats(stress_values),
                    "by_symbol": by_symbol,
                    "selection_score_train": float(train.sum()) if len(train) else -1e12,
                    "family_index": family_index,
                })
    # Train is the only ranking key.  Full/holdout top tables are descriptive
    # views, not an acceptance decision.
    ranked = sorted(rows, key=lambda row: (row["selection_score_train"], float(row["train"].get("pf") or -1e9)), reverse=True)
    return {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_CAUSAL_GRID_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": scope_days, "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()},
        "grid": {"families": len(families), "rows": len(rows), "entry_windows": list(WINDOWS), "horizons": list(HORIZONS), "base_cost_bps": BASE_COST_BPS, "stress_extra_cost_bps": STRESS_COST_BPS},
        "selection_policy": "pre-registered causal threshold neighborhoods; train-only ranking; no holdout selection",
        "top_train": ranked[:100],
        "top_full": sorted(rows, key=lambda row: float(row["full"]["net_bps"]), reverse=True)[:100],
        "top_holdout": sorted(rows, key=lambda row: float(row["holdout"]["net_bps"]), reverse=True)[:100],
        "rows": rows,
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--save", default="analysis/reports/transition_long_causal_grid_search_1800d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])} families={report['grid']['families']}")
    for row in report["top_train"][:25]:
        print(row["family"], row["params"], f"w{row['entry_window_bars']}", f"h{row['horizon_bars']}", "n", row["full"]["trades"], "full", round(row["full"]["net_bps"], 1), "train", round(row["train"]["net_bps"], 1), "hold", round(row["holdout"]["net_bps"], 1), "recent", round(row["recent_120d"]["net_bps"], 1))


if __name__ == "__main__":
    main()
