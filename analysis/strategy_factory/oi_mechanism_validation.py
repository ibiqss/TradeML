# -*- coding: utf-8 -*-
"""Strict validation of the recent winners from ``oi_mechanism_scan``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.oi_mechanism_scan import (
    SYMBOLS,
    BASE_COST_BPS,
    Candidate,
    build_frame,
    candidates,
)


EXTRA_STRESS_BPS = 20.0
SHIFTS = (-8, -4, -2, -1, 1, 2, 4, 8)
TOP = (
    ("hv_short_oi_buildup_breakdown", 16),
    ("hv_short_oi_buildup_breakdown", 24),
    ("hv_short_upper_rejection", 24),
    ("hv_short_failed_breakout_oi", 24),
    ("range_short_upper_oi_fall", 16),
    ("hv_short_long_liquidation", 16),
)


def selected_timestamps(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    idx = frame.index[signal.fillna(False)]
    chosen: list[pd.Timestamp] = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(hours=horizon):
            chosen.append(ts)
            last = ts
    return pd.Index(chosen)


def gross_returns(frame: pd.DataFrame, signal: pd.Series, side: str, horizon: int) -> pd.Series:
    chosen = selected_timestamps(frame, signal, horizon)
    if len(chosen) == 0:
        return pd.Series(dtype=float)
    entry = frame.open.shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    values = ((frame.close.shift(-horizon) - entry) / entry) * 10000.0 * direction
    return values.reindex(pd.Index(chosen)).dropna()


def stats(values: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = values.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins = net[net > 0].sum()
    losses = -net[net < 0].sum()
    curve = net.cumsum()
    return {
        "trades": int(len(net)),
        "net_bps": float(net.sum()),
        "pf": float(wins / losses) if losses else None,
        "win_rate": float((net > 0).mean()),
        "max_dd_bps": float((curve.cummax() - curve).max()),
    }


def recent_values(frames: dict[str, pd.DataFrame], candidate: Candidate) -> tuple[pd.Series, dict[str, int], dict[str, pd.Series]]:
    chunks: list[pd.Series] = []
    counts: dict[str, int] = {}
    source: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        end = frame.index.max()
        signal = candidate.signal(frame).fillna(False)
        values = gross_returns(frame, signal, candidate.side, candidate.horizon)
        values = values[values.index >= end - pd.Timedelta(days=270)]
        chunks.append(values)
        counts[symbol] = int(len(values))
        source[symbol] = values
    return pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float), counts, source


def shifted_values(frames: dict[str, pd.DataFrame], candidate: Candidate, shift: int) -> pd.Series:
    chunks: list[pd.Series] = []
    for symbol, frame in frames.items():
        end = frame.index.max()
        original = candidate.signal(frame).fillna(False)
        idx = selected_timestamps(frame, original, candidate.horizon)
        idx = idx[idx >= end - pd.Timedelta(days=270)] + pd.Timedelta(hours=shift)
        idx = idx.intersection(frame.index)
        if len(idx):
            entry = frame.open.shift(-1)
            direction = 1.0 if candidate.side == "LONG" else -1.0
            values = ((frame.close.shift(-candidate.horizon) - entry) / entry) * 10000.0 * direction
            chunks.append(values.reindex(idx).dropna())
    return pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)


def random_null(frames: dict[str, pd.DataFrame], candidate: Candidate, counts: dict[str, int], runs: int = 500) -> dict[str, float | None]:
    rng = np.random.default_rng(20260811)
    samples: list[float] = []
    for _ in range(runs):
        total = 0.0
        valid = True
        for symbol, frame in frames.items():
            n = counts.get(symbol, 0)
            if n == 0:
                continue
            end = frame.index.max()
            eligible = frame.index[(frame.index >= end - pd.Timedelta(days=270)) & (frame.index < end - pd.Timedelta(hours=candidate.horizon + 1))]
            if len(eligible) < n:
                valid = False
                break
            idx = pd.Index(rng.choice(eligible.to_numpy(), size=n, replace=False))
            idx = idx.sort_values()
            entry = frame.open.shift(-1)
            direction = 1.0 if candidate.side == "LONG" else -1.0
            vals = (((frame.close.shift(-candidate.horizon) - entry) / entry) * 10000.0 * direction).reindex(idx).dropna()
            total += float((vals - BASE_COST_BPS).sum())
        if valid:
            samples.append(total)
    null = np.asarray(samples, dtype=float)
    return {"p05": float(np.quantile(null, 0.05)) if len(null) else None, "p50": float(np.quantile(null, 0.50)) if len(null) else None, "p95": float(np.quantile(null, 0.95)) if len(null) else None}


def walk_forward(values: pd.Series) -> dict[str, object]:
    if values.empty:
        return {"failed_windows": 6, "windows": []}
    start, end = values.index.min(), values.index.max()
    edges = pd.date_range(start, end + pd.Timedelta(hours=1), periods=7)
    windows = []
    failed = 0
    for i in range(6):
        part = values[(values.index >= edges[i]) & (values.index < edges[i + 1])]
        s = stats(part)
        passed = bool((s["trades"] or 0) >= 5 and (s["net_bps"] or -1e12) > 0 and (s["pf"] or 0) >= 1.0)
        if not passed:
            failed += 1
        windows.append({"start": edges[i].isoformat(), "end": edges[i + 1].isoformat(), **s, "passed": passed})
    return {"failed_windows": failed, "windows": windows}


def monte_carlo(values: pd.Series, runs: int = 500) -> dict[str, float | None]:
    net = (values.dropna().astype(float) - BASE_COST_BPS).to_numpy()
    if len(net) == 0:
        return {"p05": None, "p50": None, "p95": None}
    rng = np.random.default_rng(20260812)
    totals = np.asarray([rng.choice(net, size=len(net), replace=True).sum() for _ in range(runs)], dtype=float)
    return {"p05": float(np.quantile(totals, 0.05)), "p50": float(np.quantile(totals, 0.50)), "p95": float(np.quantile(totals, 0.95))}


def main() -> None:
    frames = {symbol: build_frame(symbol) for symbol in SYMBOLS}
    lookup = {(c.name, c.horizon): c for c in candidates()}
    report: list[dict[str, object]] = []
    for key in TOP:
        candidate = lookup[key]
        values, counts, _ = recent_values(frames, candidate)
        shifted = {str(shift): stats(shifted_values(frames, candidate, shift)) for shift in SHIFTS}
        random = random_null(frames, candidate, counts)
        real = stats(values)
        item = {
            "candidate": candidate.name,
            "side": candidate.side,
            "family": candidate.family,
            "horizon": candidate.horizon,
            "mechanism": candidate.mechanism,
            "real": real,
            "per_symbol_counts": counts,
            "last120": stats(values[values.index >= values.index.max() - pd.Timedelta(days=120)]) if not values.empty else stats(values),
            "holdout81d": stats(values[values.index >= values.index.max() - pd.Timedelta(days=81)]) if not values.empty else stats(values),
            "extra_cost_20bps": stats(values, extra_cost=EXTRA_STRESS_BPS),
            "shifted": shifted,
            "shifted_better_count": sum((v["net_bps"] or -1e12) > (real["net_bps"] or -1e12) for v in shifted.values()),
            "random_timing": random,
            "walk_forward": walk_forward(values),
            "monte_carlo": monte_carlo(values),
        }
        report.append(item)
        print(candidate.name, "H" + str(candidate.horizon), real, "R120", item["last120"], "shift_better", item["shifted_better_count"], "WF_fail", item["walk_forward"]["failed_windows"], "MC", item["monte_carlo"]["p05"], "stress20", item["extra_cost_20bps"]["net_bps"])
    path = Path("analysis/reports/oi_mechanism_validation_11coin.json")
    path.write_text(json.dumps({"base_cost_bps": BASE_COST_BPS, "extra_stress_bps": EXTRA_STRESS_BPS, "results": report}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
