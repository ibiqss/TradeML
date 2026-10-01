"""Research-only recurrence diagnostic for one Transition LONG mechanism.

This is deliberately a single pre-declared mechanism (volume dry-up followed by
re-acceleration).  Unlike the first-hit screen, it permits a new event after
the previous position's horizon, so the 730-day sample is not silently reduced
to one signal per regime episode.  It never writes candidates or live config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow direct execution from the repository root (`python tools/...py`) while
# preserving the package imports used by the other research labs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import transition_episode_long_search as base
from tools.transition_long_independent_mechanism_screen_v3 import _prepare


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (96, 192, 288, 432, 720, 960)
COOLDOWNS = (0, 12, 24, 48, 96)
BASE_COST = 20.0
STRESS_EXTRA = 30.0
REGIME = "TRANSITION"


def _dryup_reaccel(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["transition_age"] >= 1)
        & (frame["rvol20"].shift(1) <= 0.80)
        & (frame["rvol20"] >= 1.20)
        & (frame["close"] > frame["ema12"])
        & (frame["close_location"] >= 0.60)
        & (frame["flow_delta"] >= 0.0)
        & (frame["peer_basket_return_24"] >= 0.0)
    )


def _all_positions(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME)
    values = (signal & regime).fillna(False).to_numpy(dtype=bool)
    lo = int(frame.index.searchsorted(start, side="left"))
    hi = int(frame.index.searchsorted(end, side="right")) - 1
    return [int(i) for i in np.flatnonzero(values[lo : hi + 1]) + lo]


def _cooldown_positions(raw: list[int], horizon: int, cooldown: int) -> list[int]:
    out: list[int] = []
    last_entry = -10**9
    last_exit = -10**9
    for pos in sorted(raw):
        if pos < last_exit or pos < last_entry + int(cooldown):
            continue
        out.append(int(pos))
        last_entry = int(pos)
        last_exit = int(pos) + int(horizon)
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
    frames = base._load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prepare(f) for s, f in frames.items()}
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=round(scope_days * 0.30))
    rows: list[dict[str, Any]] = []
    for cooldown in COOLDOWNS:
        for horizon in HORIZONS:
            all_values: list[np.ndarray] = []
            all_times: list[pd.DatetimeIndex] = []
            by_symbol: dict[str, Any] = {}
            for symbol, frame in frames.items():
                raw = _all_positions(frame, _dryup_reaccel(frame), start, end)
                pos = _cooldown_positions(raw, horizon, cooldown)
                values, times = base._returns(frame, pos, horizon, BASE_COST)
                stress, _ = base._returns(frame, pos, horizon, BASE_COST + STRESS_EXTRA)
                train = values[times < split] if len(values) else values
                hold = values[times >= split] if len(values) else values
                recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else values
                by_symbol[symbol] = {
                    "raw_signals": len(raw), "eligible_entries": len(pos),
                    "full": _stats(values), "train": _stats(train),
                    "holdout": _stats(hold), "recent_120d": _stats(recent),
                    "stress": _stats(stress),
                }
                all_values.append(values); all_times.append(times)
            values = np.concatenate(all_values) if all_values else np.empty(0)
            times = all_times[0].append(all_times[1:]) if all_times else pd.DatetimeIndex([], tz="UTC")
            if len(times):
                order = np.argsort(times.to_numpy()); values, times = values[order], times[order]
            rows.append({
                "mechanism": "volume_dryup_reaccel",
                "entry_policy": "all_transition_signals_after_position_exit",
                "cooldown_bars": cooldown, "horizon_bars": horizon,
                "full": _stats(values),
                "train": _stats(values[times < split] if len(values) else values),
                "holdout": _stats(values[times >= split] if len(values) else values),
                "recent_120d": _stats(values[times >= end - pd.Timedelta(days=120)] if len(values) else values),
                "stress": _stats(values - STRESS_EXTRA if len(values) else values),
                "by_symbol": by_symbol,
            })
    return {
        "schema_version": "transition_volume_dryup_recurrence_v1",
        "report": "TRANSITION_VOLUME_DRYUP_RECURRENCE_730D",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False,
        "regime": REGIME, "side_scope": "LONG_ONLY", "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "end": end.isoformat(), "holdout_days": round(scope_days * 0.30)},
        "mechanism_policy": "one mechanism only; no cross-family stacking; one position at a time per symbol; recurrence allowed after exit",
        "costs": {"base_bps": BASE_COST, "stress_extra_bps": STRESS_EXTRA},
        "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_volume_dryup_recurrence_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)))
    path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in sorted(report["rows"], key=lambda item: item["full"]["net_bps"], reverse=True)[:15]:
        print(row["cooldown_bars"], row["horizon_bars"], row["full"], "hold", row["holdout"], "recent", row["recent_120d"])


if __name__ == "__main__":
    main()
