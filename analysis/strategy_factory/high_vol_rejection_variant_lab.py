# -*- coding: utf-8 -*-
"""Causal high-volatility rejection variants.

The variants are deliberately small mechanism families rather than an
optimizer: a volatility shock creates a liquidity sweep, the candle closes
back through the prior range boundary, and OI/flow describe whether the move
was forced positioning or fresh continuation.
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

from analysis.strategy_factory.high_vol_state_transition_lab import (  # noqa: E402
    BASE_COST_BPS,
    SYMBOLS,
    build,
    selected,
    stats,
    values_at,
)


HORIZONS = (48, 96, 288, 576)


def variants(f: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    up = (f.atr_rel288 >= 1.20) & (f.ret48 >= 0.015)
    down = (f.atr_rel288 >= 1.20) & (f.ret48 <= -0.015)
    up_soft = (f.atr_rel288 >= 1.20) & (f.ret48 >= 0.010)
    down_soft = (f.atr_rel288 >= 1.20) & (f.ret48 <= -0.010)
    up_extreme = (f.atr_rel288 >= 1.50) & (f.ret48 >= 0.015)
    down_extreme = (f.atr_rel288 >= 1.50) & (f.ret48 <= -0.015)
    high_sweep = f.high >= f.high48_prev
    low_sweep = f.low <= f.low48_prev
    # A larger sweep is more selective, but remains causal because it uses
    # only the current candle's high/low and the prior 48-bar boundary.
    high_sweep_large = f.high >= f.high48_prev * 1.001
    low_sweep_large = f.low <= f.low48_prev * 0.999
    high_reject = high_sweep & (f.close < f.high48_prev) & (f.close_location <= 0.40)
    low_reclaim = low_sweep & (f.close > f.low48_prev) & (f.close_location >= 0.60)
    high_reject_large = high_sweep_large & (f.close < f.high48_prev) & (f.close_location <= 0.40)
    low_reclaim_large = low_sweep_large & (f.close > f.low48_prev) & (f.close_location >= 0.60)
    oi_long = f.oi48 <= -0.005
    oi_short = f.oi48 >= 0.005
    oi_long_soft = f.oi48 <= -0.002
    oi_short_soft = f.oi48 >= 0.002
    flow_up = f.flow12 >= 0
    flow_down = f.flow12 <= 0
    flow_up_strong = f.flow12 >= 0.02
    flow_down_strong = f.flow12 <= -0.02
    flow_up_mid = f.flow12 >= 0.01
    flow_down_mid = f.flow12 <= -0.01
    flip_up = f.flow_flip_up & (f.flow12 >= 0.02)
    flip_down = f.flow_flip_down & (f.flow12 <= -0.02)
    fund_pos = f.funding_rate >= 0
    fund_neg = f.funding_rate <= 0
    return {
        # Forced-selling flush followed by a true failed breakdown.
        "long_sweep_flow": ("LONG", down & oi_long & low_reclaim & flow_up),
        "long_sweep_flip": ("LONG", down & oi_long & low_reclaim & flip_up),
        "long_sweep_flip_soft": ("LONG", down_soft & oi_long_soft & low_reclaim & flip_up),
        "long_sweep_flow_soft": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up),
        "long_sweep_flow_soft_strong": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up_strong),
        "long_sweep_flow_soft_mid": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up_mid),
        "long_sweep_flow_soft_bullcandle": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up & (f.close > f.open)),
        "long_sweep_flow_soft_confirmed": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up & (flow_up_strong | (f.close > f.open))),
        "long_sweep_flow_soft_bookside": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up & f.book_bid_side),
        "long_sweep_flow_soft_bookreplenish": ("LONG", down_soft & oi_long_soft & low_reclaim & flow_up & f.book_bid_side & f.book_bid_replenished),
        "long_sweep_flip_extreme": ("LONG", down_extreme & oi_long & low_reclaim & flip_up),
        "long_sweep_flip_oi_stable": ("LONG", down & oi_long & low_reclaim & flip_up & f.oi_stable),
        "long_sweep_large_flow": ("LONG", down & oi_long & low_reclaim_large & flow_up),
        "long_sweep_large_flip": ("LONG", down & oi_long & low_reclaim_large & flip_up),
        "long_sweep_flow_funding": ("LONG", down & oi_long & low_reclaim & flow_up & fund_neg),
        "long_sweep_flip_funding": ("LONG", down & oi_long & low_reclaim & flip_up & fund_neg),
        # New-long upshock, then a failed high sweep with seller flow.
        "short_sweep_flow": ("SHORT", up & oi_short & high_reject & flow_down),
        "short_sweep_flip": ("SHORT", up & oi_short & high_reject & flip_down),
        "short_sweep_flip_soft": ("SHORT", up_soft & oi_short_soft & high_reject & flip_down),
        "short_sweep_flow_soft": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down),
        "short_sweep_flow_soft_strong": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down_strong),
        "short_sweep_flow_soft_mid": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down_mid),
        "short_sweep_flow_soft_bearcandle": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down & (f.close < f.open)),
        "short_sweep_flow_soft_confirmed": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down & (flow_down_strong | (f.close < f.open))),
        "short_sweep_flow_soft_bookside": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down & f.book_ask_side),
        "short_sweep_flow_soft_bookdeplete": ("SHORT", up_soft & oi_short_soft & high_reject & flow_down & f.book_ask_side & f.book_bid_depleted),
        "short_sweep_flow_extreme": ("SHORT", up_extreme & oi_short & high_reject & flow_down),
        "short_sweep_flip_oi_stable": ("SHORT", up & oi_short & high_reject & flip_down & f.oi_stable),
        "short_sweep_large_flow": ("SHORT", up & oi_short & high_reject_large & flow_down),
        "short_sweep_large_flip": ("SHORT", up & oi_short & high_reject_large & flip_down),
        "short_sweep_flow_funding": ("SHORT", up & oi_short & high_reject & flow_down & fund_pos),
        "short_sweep_flip_funding": ("SHORT", up & oi_short & high_reject & flip_down & fund_pos),
        # Covering upshock: no fresh OI, but rejection still needs seller flow.
        "short_cover_sweep": ("SHORT", up & (f.oi48 <= -0.005) & high_reject & flow_down),
        "short_cover_sweep_flip": ("SHORT", up & (f.oi48 <= -0.005) & high_reject & flip_down),
    }


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    rows = []
    for name in variants(frames["SOL"]):
        side = variants(frames["SOL"])[name][0]
        for horizon in HORIZONS:
            pooled: list[pd.Series] = []
            counts: dict[str, int] = {}
            for symbol, frame in frames.items():
                sig = variants(frame)[name][1]
                end = frame.index.max()
                ev = selected(frame, sig, horizon)
                ev = ev[ev >= end - pd.Timedelta(days=270)]
                vals = values_at(frame, ev, side, horizon)
                pooled.append(vals)
                counts[symbol] = len(vals)
            all_values = pd.concat(pooled).sort_index() if pooled else pd.Series(dtype=float)
            end = max(frame.index.max() for frame in frames.values())
            row = {
                "mechanism": name,
                "side": side,
                "horizon_bars": horizon,
                "stats": stats(all_values),
                "last120": stats(all_values[all_values.index >= end - pd.Timedelta(days=120)]),
                "holdout81d": stats(all_values[all_values.index >= end - pd.Timedelta(days=81)]),
                "extra_cost_20bps": stats(all_values, extra_cost=20.0),
                "counts": counts,
            }
            rows.append(row)
            if (row["stats"]["net_bps"] or -1e12) > 0 or (row["last120"]["net_bps"] or -1e12) > 0:
                print(name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"])
    rows.sort(key=lambda x: ((x["last120"]["net_bps"] or -1e12), (x["stats"]["net_bps"] or -1e12)), reverse=True)
    path = Path("analysis/reports/high_vol_rejection_variant_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:24]:
        print(row["mechanism"], "H" + str(row["horizon_bars"]), row["stats"]["trades"], round(row["stats"]["net_bps"] or 0, 1), round(row["last120"]["net_bps"] or 0, 1), round(row["holdout81d"]["net_bps"] or 0, 1), row["counts"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
