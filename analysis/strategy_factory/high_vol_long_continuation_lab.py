# -*- coding: utf-8 -*-
"""Long-only high-volatility continuation and reclaim mechanisms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_state_transition_lab import BASE_COST_BPS, SYMBOLS, build, selected, stats, values_at  # noqa: E402


def long_variants(f: pd.DataFrame) -> dict[str, pd.Series]:
    up = (f.atr_rel288 >= 1.20) & (f.ret48 >= 0.010)
    down = (f.atr_rel288 >= 1.20) & (f.ret48 <= -0.010)
    breakout = (f.close > f.high48_prev) & (f.close_location >= 0.60)
    reclaim = (f.close > f.low48_prev) & (f.close_location >= 0.60)
    oi_down = f.oi48 <= -0.002
    oi_up = f.oi48 >= 0.002
    flow_up = f.flow12 >= 0
    flow_strong = f.flow12 >= 0.02
    return {
        "cover_breakout_flow": up & oi_down & breakout & flow_up,
        "cover_breakout_strong": up & oi_down & breakout & flow_strong,
        "cover_breakout_flip": up & oi_down & breakout & f.flow_flip_up,
        "buildup_breakout_flow": up & oi_up & breakout & flow_up,
        "buildup_breakout_strong": up & oi_up & breakout & flow_strong,
        "flush_reclaim_soft": down & oi_down & reclaim & flow_up,
        "flush_reclaim_strong": down & oi_down & reclaim & flow_strong,
        "flush_reclaim_flip": down & oi_down & reclaim & f.flow_flip_up,
    }


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    end = max(f.index.max() for f in frames.values())
    rows = []
    for name in long_variants(frames["SOL"]):
        for horizon in (48, 96, 288, 576):
            parts = []
            counts = {}
            for symbol, frame in frames.items():
                ev = selected(frame, long_variants(frame)[name], horizon)
                ev = ev[ev >= frame.index.max() - pd.Timedelta(days=270)]
                parts.append(values_at(frame, ev, "LONG", horizon))
                counts[symbol] = len(ev)
            pooled = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
            row = {"mechanism": name, "side": "LONG", "horizon_bars": horizon, "stats": stats(pooled), "last120": stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]), "holdout81d": stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]), "extra_cost_20bps": stats(pooled, extra_cost=20), "counts": counts}
            rows.append(row)
            if (row["stats"]["net_bps"] or -1e12) > 0 or (row["last120"]["net_bps"] or -1e12) > 0:
                print(name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"], counts)
    rows.sort(key=lambda x: ((x["last120"]["net_bps"] or -1e12), (x["stats"]["net_bps"] or -1e12)), reverse=True)
    path = Path("analysis/reports/high_vol_long_continuation_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:24]:
        print(row["mechanism"], "H" + str(row["horizon_bars"]), row["stats"]["trades"], round(row["stats"]["net_bps"] or 0, 1), round(row["last120"]["net_bps"] or 0, 1), round(row["holdout81d"]["net_bps"] or 0, 1), row["counts"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
