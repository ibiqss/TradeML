# -*- coding: utf-8 -*-
"""Validate delayed execution interpretations of the three-coin OI traces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.oi_three_coin_deep_dive import (
    BASE_COST_BPS,
    EXTRA_STRESS_BPS,
    SYMBOLS,
    enrich,
    build_frame,
    monte_carlo,
    pooled_events,
    random_null,
    signals,
    stats,
    walk_forward,
)


TARGETS = {
    "range_upper_oi_z_trap": (2, 4, 8),
    "hv_upper_rejection": (1, 2, 4),
    "hv_upper_rejection_premium_not_recovering": (1, 2, 4),
}


def main() -> None:
    frames = {s: enrich(s, build_frame(s)) for s in SYMBOLS}
    rows = []
    for signal_name, lags in TARGETS.items():
        for lag in lags:
            values, counts = pooled_events(frames, signal_name, lag=lag)
            end = max(frame.index.max() for frame in frames.values())
            last120 = values[values.index >= end - pd.Timedelta(days=120)]
            hold = values[values.index >= end - pd.Timedelta(days=81)]
            row = {
                "signal": signal_name,
                "execution_lag_hours": lag,
                "base": stats(values),
                "last120": stats(last120),
                "holdout81d": stats(hold),
                "extra_cost_20bps": stats(values, extra_cost=EXTRA_STRESS_BPS),
                "per_symbol_counts": counts,
                "random_timing": random_null(frames, counts, lag=lag),
                "walk_forward": walk_forward(values),
                "monte_carlo": monte_carlo(values),
            }
            rows.append(row)
            print(signal_name, "lag", lag, "base", row["base"], "R120", row["last120"], "hold", row["holdout81d"], "WF", row["walk_forward"]["failed_windows"], "MCp05", row["monte_carlo"]["p05"], "stress", row["extra_cost_20bps"]["net_bps"])
    path = Path("analysis/reports/oi_three_coin_lag_validation.json")
    path.write_text(json.dumps({"base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
