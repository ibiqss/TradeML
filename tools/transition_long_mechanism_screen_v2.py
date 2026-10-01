# -*- coding: utf-8 -*-
"""Research-only causal mechanism screen for TRANSITION LONG.

This screen is deliberately separate from the existing episode breakout
experiment.  It asks whether a transition episode has a *causal* acceptance
mechanism (leadership, breadth, sponsorship, retest, or failed auction), and
opens at most once per symbol/episode.  It never creates a candidate, shadow
bundle, live config, or order.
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
from tools import transition_episode_long_search as base

SYMBOLS = base.SYMBOLS
REGIME = "TRANSITION"
HORIZONS = (96, 144, 192, 288, 432, 720, 960, 1440)
ENTRY_WINDOWS = (6, 12, 24)
BASE_COST_BPS = 20.0
STRESS_EXTRA_BPS = 40.0


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    f = base._prepare(frame)
    # These are all closed-candle features.  No forward label or return is
    # used in the signal; episode entry is selected only from candles inside
    # the current transition episode.
    f["leader"] = (
        (f["relative_strength_24"] >= 0.0)
        & (f["relative_strength_24"] > f["relative_strength_24"].shift(1))
        & (f["peer_basket_return_24"] >= 0.0)
    )
    f["broad_leader"] = (
        (f["relative_strength_24"] >= 0.0025)
        & (f["peer_basket_return_24"] >= 0.0)
        & (f["peer_count"] >= 1.0)
    )
    f["support"] = (f["flow_delta"] >= 0.0) & (f["taker_buy_ratio"] >= 0.50)
    f["sponsorship"] = (f["flow_delta"] >= 0.0) & (f["oi_pct_6"] >= 0.0)
    f["strong_sponsorship"] = (f["flow_delta"] >= 0.0) & (f["oi_pct_6"] >= 0.01)
    f["expansion"] = (f["range_ratio"] >= 1.10) & (f["rvol20"] >= 1.0) & (f["close_location"] >= 0.60)
    f["breakout"] = (f["close"] > f["high48_prev"]) & (f["close_location"] >= 0.60)
    f["short_breakout"] = (f["close"] > f["high20_prev"]) & (f["close_location"] >= 0.60) & (f["rvol20"] >= 1.0)
    f["retest"] = (
        (f["close"].shift(1) > f["high48_prev"].shift(1))
        & (f["low"] <= f["high48_prev"].shift(1))
        & (f["close"] > f["high48_prev"].shift(1))
        & (f["close"] > f["close"].shift(1))
    )
    f["sweep"] = (
        (f["low"] < f["low48_prev"])
        & (f["close"] > f["low48_prev"])
        & (f["close_location"] >= 0.60)
        & (f["close"] > f["close"].shift(1))
    )
    f["ema_reclaim"] = (
        (f["low"] <= f["ema24"])
        & (f["close"] > f["ema24"])
        & (f["close_location"] >= 0.55)
    )
    f["rotating_leader"] = (
        (f["relative_strength_24"].shift(1) < 0.0)
        & (f["relative_strength_24"] >= 0.0)
        & (f["relative_strength_24"] > f["relative_strength_24"].shift(1))
        & (f["peer_basket_return_24"] >= 0.0)
    )
    f["risk_on"] = (f["return24"] >= 0.0) & (f["ema_gap"] >= 0.0) & (f["peer_basket_return_24"] >= 0.0)
    f["oi_flush"] = (f["oi_pct_6"] <= -0.01) & (f["funding_z_48"] <= 0.0)
    f["flow_flip"] = (f["flow_z48"] >= 0.0) & (f["flow_delta"] >= 0.0)
    return f


def _catalog(f: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    # Every rule is a pre-declared mechanism family.  The catalog intentionally
    # keeps filters conjunctive but sparse; it is not a post-result optimizer.
    return {
        "leader_breakout_sponsored": (
            "Relative leader + 48h breakout + positive flow/OI sponsorship.",
            f["leader"] & f["breakout"] & f["expansion"] & f["sponsorship"],
        ),
        "broad_leader_breakout": (
            "Breadth-supported relative leader + 48h breakout with positive participation.",
            f["broad_leader"] & f["breakout"] & f["expansion"] & f["support"],
        ),
        "leader_retest_sponsored": (
            "Leader holds a prior breakout on retest and retains sponsorship.",
            f["leader"] & f["retest"] & f["sponsorship"],
        ),
        "leader_lower_sweep": (
            "Relative leader rejects a lower-range failed auction with constructive flow.",
            f["leader"] & f["sweep"] & f["support"],
        ),
        "leader_ema_reclaim": (
            "Leader reclaims EMA24 inside transition with positive participation.",
            f["leader"] & f["ema_reclaim"] & f["support"],
        ),
        "rotating_leader_acceptance": (
            "Relative strength crosses from lagging to leading while breadth is positive.",
            f["rotating_leader"] & (f["close"] > f["ema12"]) & f["support"],
        ),
        "rotating_leader_breakout": (
            "New relative leader confirms with a local expansion breakout.",
            f["rotating_leader"] & f["short_breakout"] & f["support"],
        ),
        "sponsored_breakout": (
            "Transition breakout with flow/OI sponsorship, independent of relative rank.",
            f["breakout"] & f["expansion"] & f["sponsorship"],
        ),
        "sponsored_retest": (
            "Transition breakout retest/reclaim with positive flow and OI.",
            f["retest"] & f["sponsorship"],
        ),
        "flush_reclaim_leader": (
            "OI/funding flush is reclaimed by a relative leader; not a blind dip buy.",
            f["leader"] & f["oi_flush"] & f["sweep"] & f["support"],
        ),
        "flow_flip_expansion": (
            "Flow flips constructive as transition expands and closes strongly.",
            f["risk_on"] & f["flow_flip"] & f["expansion"] & (f["close"] > f["ema12"]),
        ),
        "leader_expansion_sponsored": (
            "Leader expansion above EMA12 with explicit OI sponsorship.",
            f["leader"] & f["expansion"] & (f["close"] > f["ema12"]) & f["strong_sponsorship"],
        ),
    }


def _stats(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = v[v > 0.0]
    losses = v[v < 0.0]
    eq = np.cumsum(v)
    dd = np.maximum.accumulate(eq) - eq
    return {
        "trades": int(len(v)),
        "net_bps": float(v.sum()),
        "avg_bps": float(v.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((v > 0.0).mean()),
        "max_dd_bps": float(dd.max()),
    }


def _eval(frame: pd.DataFrame, cond: pd.Series, window: int, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    eps = []
    vals = cond.fillna(False).astype(bool).to_numpy()
    for ep_start, ep_end in base._episodes(frame):
        ep_start = max(ep_start, int(frame.index.searchsorted(start, side="left")))
        ep_end = min(ep_end, int(frame.index.searchsorted(end, side="right")) - 1)
        if ep_start > ep_end:
            continue
        stop = min(ep_end, ep_start + int(window) - 1)
        hits = np.flatnonzero(vals[ep_start : stop + 1])
        if len(hits):
            eps.append(ep_start + int(hits[0]))
    pos = base._non_overlapping_positions(eps, horizon)
    values, times = base._returns(frame, pos, horizon, BASE_COST_BPS)
    stress, _ = base._returns(frame, pos, horizon, BASE_COST_BPS + STRESS_EXTRA_BPS)
    return {"full": _stats(values), "stress": _stats(stress), "positions": pos, "times": times}


def run(scope_days: int = 1800) -> dict[str, Any]:
    frames = base._load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=round(scope_days * 0.30))
    rows: list[dict[str, Any]] = []
    for mechanism in sorted(_catalog(frames[SYMBOLS[0]])):
        for window in ENTRY_WINDOWS:
            for horizon in HORIZONS:
                by_symbol: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    r = _eval(frame, _catalog(frame)[mechanism][1] & frame.attrs["_contract_regime_table"]["regime_id"].eq(REGIME), window, horizon, start, end)
                    values = base._returns(frame, r["positions"], horizon, BASE_COST_BPS)[0]
                    times = r["times"]
                    train = values[times < split] if len(values) else values
                    hold = values[times >= split] if len(values) else values
                    recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else values
                    by_symbol[symbol] = {
                        "full": r["full"], "train": _stats(train), "holdout": _stats(hold), "recent_120d": _stats(recent),
                        "stress": r["stress"], "episode_entries": len(r["positions"]),
                    }
                full_values = [by_symbol[s]["full"] for s in SYMBOLS]
                train_values = [by_symbol[s]["train"] for s in SYMBOLS]
                hold_values = [by_symbol[s]["holdout"] for s in SYMBOLS]
                recent_values = [by_symbol[s]["recent_120d"] for s in SYMBOLS]
                stress_values = [by_symbol[s]["stress"] for s in SYMBOLS]
                def pooled(xs: list[dict[str, Any]]) -> dict[str, Any]:
                    return {"trades": sum(int(x["trades"]) for x in xs), "net_bps": float(sum(float(x["net_bps"]) for x in xs))}
                rows.append({
                    "mechanism": mechanism, "description": _catalog(frames[SYMBOLS[0]])[mechanism][0],
                    "entry_window_bars": window, "horizon_bars": horizon,
                    "full": pooled(full_values), "train": pooled(train_values), "holdout": pooled(hold_values),
                    "recent_120d": pooled(recent_values), "stress": pooled(stress_values), "by_symbol": by_symbol,
                    "score": float(pooled(train_values)["net_bps"] + pooled(hold_values)["net_bps"]),
                })
    rows.sort(key=lambda x: x["score"], reverse=True)
    return {
        "schema_version": "transition_long_mechanism_screen_v2",
        "report": "TRANSITION_LONG_MECHANISM_SCREEN_V2",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False,
        "side_scope": "LONG_ONLY", "regime": REGIME, "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()},
        "catalog": "fixed causal episode mechanisms; one entry per symbol/episode; no holdout selection",
        "costs": {"base_bps": BASE_COST_BPS, "stress_extra_bps": STRESS_EXTRA_BPS},
        "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True,
        "rows": rows, "top_full": sorted(rows, key=lambda x: x["full"]["net_bps"], reverse=True)[:100],
        "top_holdout": sorted(rows, key=lambda x: x["holdout"]["net_bps"], reverse=True)[:100],
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope-days", type=int, default=1800)
    p.add_argument("--save", default="analysis/reports/transition_long_mechanism_screen_v2_1800d_20260902.json")
    a = p.parse_args()
    report = run(max(180, int(a.scope_days)))
    path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in sorted(report["rows"], key=lambda x: x["full"]["net_bps"], reverse=True)[:25]:
        print(row["mechanism"], row["entry_window_bars"], row["horizon_bars"], row["full"], "hold", row["holdout"], "recent", row["recent_120d"], "stress", row["stress"])


if __name__ == "__main__":
    main()
