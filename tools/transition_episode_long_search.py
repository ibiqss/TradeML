# -*- coding: utf-8 -*-
"""Research-only episode-level LONG mechanisms for the TRANSITION regime.

The regular transition screens emit a signal whenever a local pattern appears.
This lab tests a different causal hypothesis: a TRANSITION is an episode and a
symbol may open at most one long during that episode.  The entry is the first
closed-candle confirmation in a pre-declared window; no PnL-based selection or
candidate/bundle generation is performed.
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

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames

SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZONS = (24, 48, 72, 96, 120, 144, 192, 288, 432)
ENTRY_WINDOWS = (3, 6, 12, 24)
BASE_COST_BPS = 20.0
STRESS_COST_BPS = 40.0


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index)
    is_transition = regime.eq(REGIME)
    age = np.zeros(len(value), dtype=np.int16)
    run = 0
    for i, flag in enumerate(is_transition.to_numpy()):
        run = run + 1 if bool(flag) else 0
        age[i] = run
    value["transition_age"] = age
    value["ema_gap"] = value["ema24"] / value["ema96"] - 1.0
    value["ema_slope6"] = value["ema24"].pct_change(6)
    value["ret6"] = value["close"].pct_change(6)
    value["vwap24"] = value["quote_volume"].rolling(24, min_periods=12).sum() / value["volume"].rolling(24, min_periods=12).sum()
    value["vwap24_slope"] = value["vwap24"].pct_change(6)
    value["range_ratio"] = _safe_div(value["range"], value["range20_mean"])
    value["bull"] = (
        (value["return24"] >= 0.0)
        & (value["ema_gap"] >= 0.0)
        & (value["peer_basket_return_24"] >= 0.0)
        & (value["relative_strength_24"] >= 0.0)
    )
    value["support"] = (value["flow_delta"] >= 0.0) & (value["taker_buy_ratio"] >= 0.50)
    value["sponsorship"] = (value["flow_delta"] >= 0.0) & (value["oi_pct_6"] >= 0.0)
    value["expansion"] = (value["range_ratio"] >= 1.10) & (value["rvol20"] >= 1.0) & (value["close_location"] >= 0.60)
    value["leader"] = (
        (value["relative_strength_24"] >= 0.0)
        & (value["relative_strength_24"] > value["relative_strength_24"].shift(1))
        & (value["peer_basket_return_24"] >= 0.0)
    )
    value["breakout"] = (value["close"] > value["high48_prev"]) & (value["close_location"] >= 0.60)
    value["retest"] = (
        (value["close"].shift(1) > value["high48_prev"].shift(1))
        & (value["low"] <= value["high48_prev"].shift(1))
        & (value["close"] > value["high48_prev"].shift(1))
        & (value["close"] > value["close"].shift(1))
    )
    value["ema_reclaim"] = (
        (value["low"] <= value["ema24"])
        & (value["close"] > value["ema24"])
        & (value["close_location"] >= 0.55)
    )
    value["sweep_reclaim"] = (
        (value["low"] < value["low48_prev"])
        & (value["close"] > value["low48_prev"])
        & (value["close_location"] >= 0.60)
        & (value["close"] > value["close"].shift(1))
    )
    value["vwap_reclaim"] = (
        (value["close"] > value["vwap24"])
        & (value["close"].shift(1) <= value["vwap24"].shift(1))
        & (value["vwap24_slope"] >= 0.0)
        & (value["close_location"] >= 0.55)
    )
    value["negative_funding_reclaim"] = (
        (value["funding_z_48"] <= -0.5)
        & (value["return24"] <= 0.0)
        & value["ema_reclaim"]
    )
    value["oi_capitulation"] = (
        value["sweep_reclaim"]
        & (value["oi_pct_6"] <= -0.01)
        & (value["funding_z_48"] <= 0.0)
        & (value["flow_delta"] <= 0.0)
    )
    value["sell_absorption"] = (
        (value["agg_large_sell_quote_10k"] > value["sell_p90_10k_240"])
        & (value["large_delta_ratio_10k"] <= -0.03)
        & value["sweep_reclaim"]
    )
    value["compression_expansion"] = (
        (value["compression_ratio96"].shift(1) <= 1.0)
        & value["expansion"]
        & value["bull"]
    )
    value["ema_reaccel"] = (
        (value["ema_gap"] >= 0.0)
        & (value["ema_slope6"] > 0.0)
        & (value["close"] > value["ema24"])
        & (value["ret6"] >= 0.0)
        & value["support"]
    )
    value["breakout_acceptance"] = value["breakout"] & value["expansion"] & value["support"] & (value["peer_basket_return_24"] >= 0.0)
    value["breakout_sponsored"] = value["breakout_acceptance"] & value["sponsorship"]
    value["leader_expansion"] = value["leader"] & value["expansion"] & (value["close"] > value["ema12"])
    return value


def _episodes(frame: pd.DataFrame) -> list[tuple[int, int]]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).to_numpy()
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(regime):
        if not regime[i]:
            i += 1
            continue
        start = i
        while i + 1 < len(regime) and regime[i + 1]:
            i += 1
        out.append((start, i))
        i += 1
    return out


def _catalog(frame: pd.DataFrame) -> dict[str, pd.Series]:
    # These are mechanisms, not threshold variants.  Entry windows are tested
    # as a pre-registered timing tolerance around the same setup.
    return {
        "episode_onset_bull": frame["bull"],
        "episode_breakout_acceptance": frame["breakout_acceptance"],
        "episode_breakout_sponsored": frame["breakout_sponsored"],
        "episode_breakout_retest": frame["retest"] & frame["support"],
        "episode_ema_reacceleration": frame["ema_reaccel"] & frame["bull"],
        "episode_ema_pullback_reclaim": frame["ema_reclaim"] & frame["bull"] & frame["support"],
        "episode_sweep_reclaim": frame["sweep_reclaim"] & frame["support"],
        "episode_vwap_reclaim": frame["vwap_reclaim"] & frame["bull"],
        "episode_leader_expansion": frame["leader_expansion"],
        "episode_compression_expansion": frame["compression_expansion"] & frame["support"],
        "episode_negative_funding_reclaim": frame["negative_funding_reclaim"] & frame["support"],
        "episode_oi_capitulation_reclaim": frame["oi_capitulation"],
        "episode_sell_absorption_reclaim": frame["sell_absorption"],
    }


def _episode_positions(frame: pd.DataFrame, condition: pd.Series, window: int) -> list[int]:
    values = condition.fillna(False).astype(bool).to_numpy()
    positions: list[int] = []
    for start, end in _episodes(frame):
        stop = min(end, start + int(window) - 1)
        hits = np.flatnonzero(values[start : stop + 1])
        if len(hits):
            positions.append(start + int(hits[0]))
    return positions


def _returns(frame: pd.DataFrame, positions: list[int], horizon: int, cost: float) -> tuple[np.ndarray, pd.DatetimeIndex]:
    kept: list[int] = []
    for p in positions:
        if p + horizon < len(frame) and p + 1 < len(frame):
            kept.append(int(p))
    if not kept:
        return np.empty(0), pd.DatetimeIndex([], tz="UTC")
    op = frame["open"].to_numpy(dtype=float)[np.asarray(kept) + 1]
    cp = frame["close"].to_numpy(dtype=float)[np.asarray(kept) + horizon]
    vals = (cp - op) / op * 10000.0 - cost
    return vals, frame.index[np.asarray(kept)]


def _non_overlapping_positions(positions: list[int], horizon: int) -> list[int]:
    """Apply the same one-position/non-overlap rule as canonical replay."""

    out: list[int] = []
    last = -10**9
    for position in sorted(int(item) for item in positions):
        if position >= last + int(horizon):
            out.append(position)
            last = position
    return out


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = values[values > 0.0]
    losses = values[values < 0.0]
    eq = np.cumsum(values)
    dd = np.maximum.accumulate(eq) - eq
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "avg_bps": float(values.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((values > 0.0).mean()),
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
    }


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    mechanism_names = set(_catalog(frames[SYMBOLS[0]]))
    for symbol in SYMBOLS[1:]:
        mechanism_names &= set(_catalog(frames[symbol]))
    for mechanism in sorted(mechanism_names):
        for window in ENTRY_WINDOWS:
            for horizon in HORIZONS:
                by_symbol: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    raw_positions = [p for p in _episode_positions(frame, _catalog(frame)[mechanism], window) if start <= frame.index[p] <= end]
                    positions = _non_overlapping_positions(raw_positions, horizon)
                    vals, times = _returns(frame, positions, horizon, BASE_COST_BPS)
                    stress_vals, _ = _returns(frame, positions, horizon, BASE_COST_BPS + STRESS_COST_BPS)
                    train = vals[times < split] if len(vals) else vals
                    hold = vals[times >= split] if len(vals) else vals
                    recent = vals[times >= end - pd.Timedelta(days=120)] if len(vals) else vals
                    by_symbol[symbol] = {"full": _stats(vals), "train": _stats(train), "holdout": _stats(hold), "recent_120d": _stats(recent), "stress": _stats(stress_vals), "raw_episodes": len(_episodes(frame)), "raw_candidates": len(raw_positions), "eligible_episodes": len(positions), "overlap_removed": max(0, len(raw_positions) - len(positions))}
                full = {"trades": sum(x["full"]["trades"] for x in by_symbol.values()), "net_bps": sum(x["full"]["net_bps"] for x in by_symbol.values())}
                train = {"trades": sum(x["train"]["trades"] for x in by_symbol.values()), "net_bps": sum(x["train"]["net_bps"] for x in by_symbol.values())}
                hold = {"trades": sum(x["holdout"]["trades"] for x in by_symbol.values()), "net_bps": sum(x["holdout"]["net_bps"] for x in by_symbol.values())}
                recent = {"trades": sum(x["recent_120d"]["trades"] for x in by_symbol.values()), "net_bps": sum(x["recent_120d"]["net_bps"] for x in by_symbol.values())}
                stress = {"trades": sum(x["stress"]["trades"] for x in by_symbol.values()), "net_bps": sum(x["stress"]["net_bps"] for x in by_symbol.values())}
                rows.append({"mechanism": mechanism, "entry_window_bars": window, "horizon_bars": horizon, "full": full, "train": train, "holdout": hold, "recent_120d": recent, "stress": stress, "by_symbol": by_symbol, "score": float(train["net_bps"] + hold["net_bps"])})
    rows.sort(key=lambda r: r["score"], reverse=True)
    return {
        "schema_version": "transition_episode_long_search_v1",
        "report": "TRANSITION_EPISODE_LONG_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "LONG_ONLY",
        "regime": REGIME,
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()},
        "mechanism_policy": {"episode_policy": "one first-confirmation entry per transition episode per symbol", "overlap_policy": "canonical non-overlap horizon applied per symbol", "mechanisms": "fixed causal catalog", "base_cost_bps": BASE_COST_BPS, "stress_extra_bps": STRESS_COST_BPS, "no_holdout_selection": True, "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True},
        "rows": rows,
        "top_full": sorted(rows, key=lambda r: r["full"]["net_bps"], reverse=True)[:100],
        "top_holdout": sorted(rows, key=lambda r: r["holdout"]["net_bps"], reverse=True)[:100],
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_episode_long_search_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in sorted(report["rows"], key=lambda r: r["full"]["net_bps"], reverse=True)[:30]:
        print(row["mechanism"], row["entry_window_bars"], row["horizon_bars"], row["full"], "hold", row["holdout"], "recent", row["recent_120d"])


if __name__ == "__main__":
    main()
