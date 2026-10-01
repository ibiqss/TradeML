# -*- coding: utf-8 -*-
"""Strict validation for promising high-vol state-transition traces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_state_transition_lab import (  # noqa: E402
    BASE_COST_BPS,
    SYMBOLS,
    build,
    mechanisms,
    selected,
    stats,
    values_at,
)


TARGETS = (
    ("short_cover_reject_core", "SHORT", 288),
    ("short_cover_reject_funding", "SHORT", 288),
    ("short_cover_reject_funding", "SHORT", 96),
    ("short_buildup_reject", "SHORT", 288),
    ("long_flush_overshoot_reclaim", "LONG", 96),
)
SHIFTS = (-96, -48, -24, -12, 12, 24, 48, 96)


def event_values(frames: dict[str, pd.DataFrame], name: str, side: str, horizon: int, shift: int = 0) -> tuple[pd.Series, dict[str, dict[str, object]]]:
    pooled = []
    detail: dict[str, dict[str, object]] = {}
    for symbol, frame in frames.items():
        end = frame.index.max()
        ev = selected(frame, mechanisms(frame)[name][1], horizon)
        ev = ev[ev >= end - pd.Timedelta(days=270)]
        vals = values_at(frame, ev + pd.Timedelta(minutes=5 * shift), side, horizon)
        pooled.append(vals)
        detail[symbol] = {"trades": len(vals), "net_bps": stats(vals)["net_bps"]}
    return (pd.concat(pooled).sort_index() if pooled else pd.Series(dtype=float)), detail


def random_null(frames: dict[str, pd.DataFrame], name: str, side: str, horizon: int, counts: dict[str, int], shift: int, runs: int = 500) -> dict[str, float | None]:
    rng = np.random.default_rng(20260817)
    totals = []
    for _ in range(runs):
        total = 0.0
        for symbol, frame in frames.items():
            n = counts.get(symbol, 0)
            if not n:
                continue
            end = frame.index.max()
            eligible = frame.index[(frame.index >= end - pd.Timedelta(days=270)) & (frame.index < end - pd.Timedelta(minutes=5 * (horizon + max(shift, 0) + 1)))]
            if len(eligible) < n:
                continue
            ev = pd.Index(rng.choice(eligible.to_numpy(), size=n, replace=False)).sort_values()
            vals = values_at(frame, ev + pd.Timedelta(minutes=5 * shift), side, horizon)
            total += float((vals - BASE_COST_BPS).sum())
        totals.append(total)
    arr = np.asarray(totals, dtype=float)
    return {"p05": float(np.quantile(arr, 0.05)), "p50": float(np.quantile(arr, 0.50)), "p95": float(np.quantile(arr, 0.95))}


def walk_forward(values: pd.Series) -> int:
    if values.empty:
        return 6
    edges = pd.date_range(values.index.min(), values.index.max() + pd.Timedelta(minutes=5), periods=7)
    failed = 0
    for i in range(6):
        s = stats(values[(values.index >= edges[i]) & (values.index < edges[i + 1])])
        failed += not ((s["trades"] or 0) >= 3 and (s["net_bps"] or -1e9) > 0 and (s["pf"] or 0) >= 1.0)
    return int(failed)


def monte_carlo(values: pd.Series, runs: int = 500) -> dict[str, float | None]:
    net = (values.dropna().astype(float) - BASE_COST_BPS).to_numpy()
    if len(net) == 0:
        return {"p05": None, "p50": None, "p95": None}
    rng = np.random.default_rng(20260818)
    totals = np.asarray([rng.choice(net, size=len(net), replace=True).sum() for _ in range(runs)])
    return {"p05": float(np.quantile(totals, 0.05)), "p50": float(np.quantile(totals, 0.50)), "p95": float(np.quantile(totals, 0.95))}


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    rows = []
    for name, side, horizon in TARGETS:
        real, detail = event_values(frames, name, side, horizon, shift=0)
        end = max(frame.index.max() for frame in frames.values())
        shifts = {}
        for shift in SHIFTS:
            vals, _ = event_values(frames, name, side, horizon, shift=shift)
            shifts[str(shift)] = stats(vals)
        counts = {s: int(detail[s]["trades"]) for s in detail}
        item = {
            "mechanism": name,
            "side": side,
            "horizon_bars": horizon,
            "real": stats(real),
            "last120": stats(real[real.index >= end - pd.Timedelta(days=120)]),
            "holdout81d": stats(real[real.index >= end - pd.Timedelta(days=81)]),
            "extra_cost_20bps": stats(real, extra_cost=20.0),
            "per_symbol": detail,
            "shifted": shifts,
            "random_timing": random_null(frames, name, side, horizon, counts, 0),
            "walk_forward_failed": walk_forward(real),
            "monte_carlo": monte_carlo(real),
        }
        rows.append(item)
        print(name, "H" + str(horizon), item["real"], "R120", item["last120"], "shifts", {k: round(v["net_bps"] or 0, 1) for k, v in shifts.items()}, "random", item["random_timing"]["p05"], "WF", item["walk_forward_failed"], "MCp05", item["monte_carlo"]["p05"])
    path = Path("analysis/reports/high_vol_state_transition_validation.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
