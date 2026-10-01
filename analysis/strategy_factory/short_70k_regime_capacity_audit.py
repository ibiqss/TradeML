# -*- coding: utf-8 -*-
"""Diagnostic capacity audit for the per-regime 70k SHORT objective.

This is not a strategy and must never be used as evidence for promotion.  It
answers only whether the observed BTC/ETH/SOL 1H regime bars contain enough
fixed-horizon downside movement to make a 70,000 bps target plausible.  It
reports a causal-looking offset schedule and an explicit hindsight upper bound
(sum of every positive bar return) so target failures are not hidden behind a
small mechanism screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import _prep  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")
HORIZONS = (48, 72, 96, 120, 144)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    return end - pd.Timedelta(days=int(days)), end


def _returns(frame: pd.DataFrame, positions: np.ndarray, horizon: int) -> np.ndarray:
    positions = positions[(positions + int(horizon)) < len(frame)]
    if not len(positions):
        return np.asarray([], dtype=float)
    entry = pd.to_numeric(frame["open"].iloc[positions + 1], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"].iloc[positions + int(horizon)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - 20.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "positive_sum_bps": 0.0, "avg_bps": None}
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "positive_sum_bps": float(values[values > 0.0].sum()), "avg_bps": float(values.mean())}


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, end = _scope(frames, scope_days)
    results: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    for regime in REGIMES:
        for horizon in HORIZONS:
            all_values: list[float] = []
            all_positive: list[float] = []
            offset_values: list[float] = []
            bars = 0
            per_symbol: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False) & (frame.index >= start) & (frame.index < end)
                positions = np.flatnonzero(mask.to_numpy())
                bars += int(len(positions))
                values = _returns(frame, positions, horizon)
                all_values.extend(values.tolist()); all_positive.extend(values[values > 0.0].tolist())
                # Best fixed offset is a capacity diagnostic, not a usable
                # signal: it chooses one of H deterministic phase offsets.
                offsets = []
                for offset in range(max(1, int(horizon))):
                    selected = positions[offset::int(horizon)]
                    offsets.append(float(_returns(frame, selected, horizon).sum()))
                best_offset = max(offsets) if offsets else 0.0
                offset_values.append(best_offset)
                per_symbol[symbol] = {"regime_bars": int(len(positions)), "all_bar_stats": _stats(values), "best_offset_net_bps": best_offset}
            all_arr = np.asarray(all_values, dtype=float); pos_arr = np.asarray(all_positive, dtype=float)
            result = {"regime": regime, "horizon_bars": int(horizon), "regime_bars": int(bars), "offset_capacity_net_bps": float(sum(offset_values)), "all_bar_net_bps": float(all_arr.sum()) if len(all_arr) else 0.0, "hindsight_positive_sum_bps": float(pos_arr.sum()) if len(pos_arr) else 0.0, "target_bps": TARGET_BPS, "offset_target_hit": bool(sum(offset_values) >= TARGET_BPS), "hindsight_target_hit": bool(pos_arr.sum() >= TARGET_BPS), "per_symbol": per_symbol}
            results[regime].append(result)
    return {"schema_version": "short_70k_regime_capacity_audit_v1", "report": "SHORT_70K_REGIME_CAPACITY_AUDIT", "diagnostic_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "target_bps_per_regime": TARGET_BPS, "interpretation": {"offset_capacity": "best fixed phase schedule; still not a causal strategy", "hindsight_positive_sum": "impossible hindsight ceiling; not tradable evidence"}, "results_by_regime": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--save", default="analysis/reports/short_70k_regime_capacity_audit_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days))); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path}")
    for regime, rows in report["results_by_regime"].items():
        best = max(rows, key=lambda item: item["offset_capacity_net_bps"]); print(regime, "bars", best["regime_bars"], "best_offset", round(best["offset_capacity_net_bps"], 1), "all", round(best["all_bar_net_bps"], 1), "hindsight+", round(best["hindsight_positive_sum_bps"], 1), "h", best["horizon_bars"])


if __name__ == "__main__":
    main()
