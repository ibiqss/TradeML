"""Research-only grid for the TRANSITION LONG dry-up/re-acceleration mechanism.

This is an exploratory, pre-declared grid around one causal hypothesis:
participation dries up, then returns with a constructive candle.  Context
variants are kept separate (OI capitulation, neutral OI, or sponsorship) and
are never OR-stacked with other mechanisms.  The module cannot create a
candidate, bundle, live config, or shadow process.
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

from tools import transition_episode_long_search as base
from tools.transition_long_independent_mechanism_screen_v3 import _prepare

SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZONS = (432, 720, 960, 1440)
WINDOWS = (0,)
DRYUPS = (0.60, 0.70, 0.80, 0.90)
REACCELS = (1.00, 1.10, 1.20, 1.40)
CLOSE_LOCATIONS = (0.55, 0.60)
FLOW_FLOORS = (0.0,)
PEER_FLOORS = (0.0,)
RANGE_FLOORS = (0.90, 1.00)
EMA_CHOICES = ("ema12",)
OI_CONTEXTS = ("none", "capitulation", "sponsorship")
BASE_COST = 20.0
STRESS_EXTRA = 30.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None,
                "win_rate": None, "max_dd_bps": 0.0}
    w, l = v[v > 0.0], v[v < 0.0]
    eq = np.cumsum(v)
    dd = np.maximum.accumulate(eq) - eq
    return {
        "trades": int(len(v)), "net_bps": float(v.sum()),
        "avg_bps": float(v.mean()),
        "pf": float(w.sum() / abs(l.sum())) if len(l) else None,
        "win_rate": float((v > 0.0).mean()),
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
    }


def _signal(frame: pd.DataFrame, *, dryup: float, reaccel: float,
            close_location: float, flow_floor: float, peer_floor: float,
            range_floor: float, ema: str, oi_context: str) -> pd.Series:
    """Build one causal signal; all context is from the closed signal bar."""
    value = (
        (frame["transition_age"] >= 1)
        & (frame["rvol20"].shift(1) <= dryup)
        & (frame["rvol20"] >= reaccel)
        & (frame["range_ratio"] >= range_floor)
        & (frame["close"] > frame[ema])
        & (frame["close_location"] >= close_location)
        & (frame["flow_delta"] >= flow_floor)
        & (frame["peer_basket_return_24"] >= peer_floor)
        & (frame["ret6"] >= 0.0)
    )
    if oi_context == "capitulation":
        value &= frame["oi_pct_6"] <= 0.0
    elif oi_context == "neutral":
        value &= frame["oi_pct_6"].abs() <= 0.01
    elif oi_context == "sponsorship":
        value &= frame["oi_pct_6"] >= 0.0
    return value.fillna(False)


def _positions(frame: pd.DataFrame, signal: pd.Series, window: int,
               start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME)
    values = (signal & regime).fillna(False).to_numpy(dtype=bool)
    lo = int(frame.index.searchsorted(start, side="left"))
    hi = int(frame.index.searchsorted(end, side="right")) - 1
    raw = [int(i) for i in np.flatnonzero(values[lo:hi + 1]) + lo]
    # The window is a causal de-duplication window, not a look-ahead filter.
    out: list[int] = []
    last = -10**9
    for pos in raw:
        if pos >= last + max(1, int(window)):
            out.append(pos)
            last = pos
    return out


def _row_stats(frames: dict[str, pd.DataFrame], params: dict[str, Any],
               start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    by_symbol: dict[str, Any] = {}
    all_values: list[np.ndarray] = []
    all_times: list[pd.DatetimeIndex] = []
    for symbol, frame in frames.items():
        signal_params = {key: params[key] for key in (
            "dryup", "reaccel", "close_location", "flow_floor",
            "peer_floor", "range_floor", "ema", "oi_context"
        )}
        sig = _signal(frame, **signal_params)
        pos = _positions(frame, sig, int(params["window"]), start, end)
        # Enforce the canonical one-position-at-a-time rule for each symbol.
        pos = base._non_overlapping_positions(pos, int(params["horizon"]))
        values, times = base._returns(frame, pos, int(params["horizon"]), BASE_COST)
        stress, _ = base._returns(frame, pos, int(params["horizon"]), BASE_COST + STRESS_EXTRA)
        train = values[times < split] if len(values) else values
        hold = values[times >= split] if len(values) else values
        recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else values
        by_symbol[symbol] = {
            "raw_signals": int(sig.loc[(sig.index >= start) & (sig.index <= end)].sum()),
            "eligible_entries": len(pos), "full": _stats(values),
            "train": _stats(train), "holdout": _stats(hold),
            "recent_120d": _stats(recent), "stress": _stats(stress),
        }
        all_values.append(values); all_times.append(times)
    values = np.concatenate(all_values) if all_values else np.empty(0)
    times = all_times[0].append(all_times[1:]) if all_times else pd.DatetimeIndex([], tz="UTC")
    if len(times):
        order = np.argsort(times.to_numpy()); values, times = values[order], times[order]
    return {
        "full": _stats(values),
        "train": _stats(values[times < split] if len(values) else values),
        "holdout": _stats(values[times >= split] if len(values) else values),
        "recent_120d": _stats(values[times >= end - pd.Timedelta(days=120)] if len(values) else values),
        "stress": _stats(values - STRESS_EXTRA if len(values) else values),
        "by_symbol": by_symbol,
    }


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = base._load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prepare(f) for s, f in frames.items()}
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    # Explicitly bounded grid: enough neighborhood to test stability without
    # silently turning this into unrestricted parameter mining.
    for horizon in HORIZONS:
        for window in WINDOWS:
            for dryup in DRYUPS:
                for reaccel in REACCELS:
                    if reaccel <= dryup:
                        continue
                    for close_location in CLOSE_LOCATIONS:
                        for flow_floor in FLOW_FLOORS:
                            for peer_floor in PEER_FLOORS:
                                for range_floor in RANGE_FLOORS:
                                    for ema in EMA_CHOICES:
                                        for oi_context in OI_CONTEXTS:
                                            params = {
                                                "dryup": dryup, "reaccel": reaccel,
                                                "close_location": close_location,
                                                "flow_floor": flow_floor, "peer_floor": peer_floor,
                                                "range_floor": range_floor, "ema": ema,
                                                "oi_context": oi_context, "window": window,
                                                "horizon": horizon,
                                            }
                                            stats = _row_stats(frames, params, start, split, end)
                                            rows.append({"mechanism": "volume_dryup_reaccel",
                                                         "params": params, **stats,
                                                         "selection_score_train": stats["train"]["net_bps"]})
    rows.sort(key=lambda r: r["selection_score_train"], reverse=True)
    return {
        "schema_version": "transition_long_dryup_reaccel_grid_v1",
        "report": "TRANSITION_LONG_DRYUP_REACCEL_GRID_730D",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False,
        "regime": REGIME, "side_scope": "LONG_ONLY", "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(),
                  "train_end": split.isoformat(), "end": end.isoformat()},
        "mechanism_policy": "one dryup/reaccel family; bounded predeclared neighborhood; no family stacking",
        "costs": {"base_bps": BASE_COST, "stress_extra_bps": STRESS_EXTRA},
        "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True,
        "grid": {"horizons": HORIZONS, "windows": WINDOWS, "dryup": DRYUPS,
                 "reaccel": REACCELS, "close_location": CLOSE_LOCATIONS,
                 "flow_floor": FLOW_FLOORS, "peer_floor": PEER_FLOORS,
                 "range_floor": RANGE_FLOORS, "ema": EMA_CHOICES,
                 "oi_context": OI_CONTEXTS},
        "rows": rows,
        "top_train": rows[:100],
        "top_full": sorted(rows, key=lambda r: r["full"]["net_bps"], reverse=True)[:100],
        "top_holdout": sorted(rows, key=lambda r: r["holdout"]["net_bps"], reverse=True)[:100],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_long_dryup_reaccel_grid_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)))
    path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in report["top_train"][:20]:
        p = row["params"]
        print(p, "full", row["full"], "hold", row["holdout"], "recent", row["recent_120d"])


if __name__ == "__main__":
    main()
