# -*- coding: utf-8 -*-
"""Causal structural stop/target exits for the rejection traces.

Stops are tied to the rejection candle's invalidation extreme plus a fraction
of ATR; no future bar is used to set the level.  This is an execution study,
not an optimizer or live configuration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_rejection_variant_lab import variants  # noqa: E402
from analysis.strategy_factory.high_vol_state_transition_lab import BASE_COST_BPS, SYMBOLS, build, selected, stats  # noqa: E402


TARGETS = (
    ("short_sweep_flow_soft", "SHORT", 96),
    ("short_sweep_flow_soft", "SHORT", 576),
    ("long_sweep_flow_soft_bullcandle", "LONG", 96),
    ("long_sweep_flow_soft_bullcandle", "LONG", 576),
    ("long_sweep_flip_soft", "LONG", 96),
)
RR_VALUES = (1.0, 1.5, 2.0)
BUFFER_ATR = 0.25


def trade_values(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int, rr: float) -> pd.Series:
    out: list[float] = []
    for ts in events:
        try:
            i = frame.index.get_loc(ts)
        except KeyError:
            continue
        if not isinstance(i, (int, np.integer)) or i + horizon >= len(frame):
            continue
        entry = float(frame.open.iloc[i + 1])
        atr = float(frame.atr48.iloc[i])
        if not np.isfinite(entry) or not np.isfinite(atr) or atr <= 0:
            continue
        if side == "SHORT":
            stop = float(frame.high.iloc[i]) + BUFFER_ATR * atr
            risk = max(stop - entry, 0.25 * atr)
            target = entry - rr * risk
        else:
            stop = float(frame.low.iloc[i]) - BUFFER_ATR * atr
            risk = max(entry - stop, 0.25 * atr)
            target = entry + rr * risk
        exit_px = float(frame.close.iloc[i + horizon])
        for j in range(i + 1, i + horizon + 1):
            hi, lo = float(frame.high.iloc[j]), float(frame.low.iloc[j])
            if side == "SHORT":
                hit_stop, hit_target = hi >= stop, lo <= target
                if hit_stop:
                    exit_px = stop
                    break
                if hit_target:
                    exit_px = target
                    break
            else:
                hit_stop, hit_target = lo <= stop, hi >= target
                if hit_stop:
                    exit_px = stop
                    break
                if hit_target:
                    exit_px = target
                    break
        direction = -1.0 if side == "SHORT" else 1.0
        out.append((exit_px - entry) / entry * 10000.0 * direction)
    return pd.Series(out, dtype=float)


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    rows = []
    for name, side, horizon in TARGETS:
        for rr in RR_VALUES:
            chunks = []
            counts = {}
            for symbol, frame in frames.items():
                ev = selected(frame, variants(frame)[name][1], horizon)
                ev = ev[ev >= frame.index.max() - pd.Timedelta(days=270)]
                chunks.append(trade_values(frame, ev, side, horizon, rr))
                counts[symbol] = len(ev)
            pooled = pd.concat(chunks, ignore_index=True) if chunks else pd.Series(dtype=float)
            row = {"mechanism": name, "side": side, "horizon_bars": horizon, "rr": rr, "stats": stats(pooled), "extra_cost_20bps": stats(pooled, extra_cost=20.0), "counts": counts}
            rows.append(row)
            print(name, side, "H" + str(horizon), "RR", rr, row["stats"], counts)
    path = Path("analysis/reports/high_vol_execution_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "buffer_atr": BUFFER_ATR, "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
