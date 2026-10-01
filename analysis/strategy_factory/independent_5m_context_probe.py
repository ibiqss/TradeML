# -*- coding: utf-8 -*-
"""Causal feature probe for selecting an independent 5m mechanism.

This is a diagnostic report, not a strategy and not an optimiser.  It measures
forward net returns for pre-declared price events split by historical OI,
positioning and taker-flow quantiles.  The frozen long_50k core is not loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.independent_5m_mechanism_screen import (
    SYMBOLS,
    _build_frame,
    _read_symbol,
    _summary,
)


EVENTS = {
    "up_break_48": lambda f: f["close"] > f["prior_high48"],
    "down_break_48": lambda f: f["close"] < f["prior_low48"],
    "up_reclaim_48": lambda f: (f["low"] < f["prior_low48"]) & (f["close"] > f["prior_low48"]),
    "down_reject_48": lambda f: (f["high"] > f["prior_high48"]) & (f["close"] < f["prior_high48"]),
    "up_break_288": lambda f: f["close"] > f["prior_high288"],
    "down_break_288": lambda f: f["close"] < f["prior_low288"],
    "up_reclaim_288": lambda f: (f["low"] < f["prior_low288"]) & (f["close"] > f["prior_low288"]),
    "down_reject_288": lambda f: (f["high"] > f["prior_high288"]) & (f["close"] < f["prior_high288"]),
    "shock_up_reclaim": lambda f: (f["atr_ratio96"] >= 1.5) & (f["low"] < f["prior_low48"]) & (f["close"] > f["prior_low48"]),
    "shock_down_reject": lambda f: (f["atr_ratio96"] >= 1.5) & (f["high"] > f["prior_high48"]) & (f["close"] < f["prior_high48"]),
}

FEATURES = (
    "oi_pct6",
    "oi_pct48",
    "oi_value_pct6",
    "taker_ls",
    "crowd_ls",
    "flow_ratio",
    "atr_ratio96",
    "vol_ratio48",
    "range_pos48",
    "eff48",
)


def _forward(frame: pd.DataFrame, positions: np.ndarray, horizon: int, side: str) -> np.ndarray:
    positions = np.asarray(positions, dtype=int)
    valid = (positions + 1 < len(frame)) & (positions + horizon < len(frame))
    positions = positions[valid]
    if len(positions) == 0:
        return np.empty(0, dtype=float)
    entry = frame["open"].to_numpy(dtype=float)[positions + 1]
    exit_price = frame["close"].to_numpy(dtype=float)[positions + horizon]
    direction = 1.0 if side == "LONG" else -1.0
    return ((exit_price - entry) / entry * 10000.0 * direction - 20.0).astype(float)


def run_probe(*, scope_days: int = 730, data_dir: str | Path = "data/historical", futures_dir: str | Path = "data/futures_context") -> dict[str, Any]:
    latest = []
    for symbol in SYMBOLS:
        data = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_5m.parquet", columns=["timestamp"])
        latest.append(pd.to_datetime(data["timestamp"], utc=True, errors="coerce").max())
    scope_end = min(latest)
    holdout_start = scope_end - pd.Timedelta(days=max(1, round(scope_days * 0.30)))
    frames = {symbol: _build_frame(_read_symbol(symbol, data_dir, scope_end, scope_days, futures_dir)) for symbol in SYMBOLS}
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        for event_name, event_builder in EVENTS.items():
            event_mask = event_builder(frame).fillna(False).astype(bool)
            event_positions = np.flatnonzero(event_mask.to_numpy())
            for side in ("LONG", "SHORT"):
                if side == "LONG" and "down_" in event_name:
                    continue
                if side == "SHORT" and "up_" in event_name:
                    continue
                for feature in FEATURES:
                    values = pd.to_numeric(frame[feature], errors="coerce")
                    usable = event_mask & values.notna()
                    positions = np.flatnonzero(usable.to_numpy())
                    if len(positions) < 20:
                        continue
                    quantile = values.loc[usable].rank(method="first", pct=True)
                    for bucket, lo, hi in (("q1", 0.0, 0.20), ("q2", 0.20, 0.40), ("q3", 0.40, 0.60), ("q4", 0.60, 0.80), ("q5", 0.80, 1.01)):
                        selected = positions[(quantile.to_numpy() >= lo) & (quantile.to_numpy() < hi)]
                        for horizon in (12, 24, 48, 96, 192):
                            pnl = _forward(frame, selected, horizon, side)
                            if len(pnl) < 8:
                                continue
                            times = frame.index[selected[: len(pnl)]]
                            rows.append({
                                "symbol": symbol,
                                "event": event_name,
                                "side": side,
                                "feature": feature,
                                "bucket": bucket,
                                "horizon_bars": horizon,
                                "full": _summary(pnl),
                                "train": _summary(pnl[times < holdout_start]),
                                "holdout": _summary(pnl[times >= holdout_start]),
                            })
    # Report only the strongest stable quantile slices, while retaining all
    # rows in the artifact for reproducibility. Stability requires positive
    # train and holdout and at least 20 total observations.
    stable = [row for row in rows if (row["full"]["trades"] >= 20 and (row["train"]["net_return_bps"] or -1e9) > 0 and (row["holdout"]["net_return_bps"] or -1e9) > 0)]
    stable.sort(key=lambda row: (row["holdout"]["net_return_bps"] or -1e9, row["full"]["net_return_bps"] or -1e9), reverse=True)
    return {
        "schema_version": "independent_5m_context_probe_v1",
        "report": "INDEPENDENT_5M_CONTEXT_PROBE",
        "strategy_role": "MECHANISM_SELECTION_DIAGNOSTIC",
        "core_link": None,
        "research_only": True,
        "symbols": list(SYMBOLS),
        "timeframe": "5m",
        "scope": {"scope_days": scope_days, "scope_start": (scope_end - pd.Timedelta(days=scope_days)).isoformat(), "scope_end": scope_end.isoformat(), "holdout_start": holdout_start.isoformat()},
        "cost_contract": {"round_trip_bps": 20.0},
        "event_count": len(rows),
        "stable_slice_count": len(stable),
        "stable_top": stable[:100],
        "all_slices": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/independent_5m_context_probe_730d_20260830.json")
    args = parser.parse_args()
    report = run_probe(scope_days=max(180, int(args.scope_days)), data_dir=args.data_dir, futures_dir=args.futures_dir)
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "event_count": report["event_count"], "stable_slices": report["stable_slice_count"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
