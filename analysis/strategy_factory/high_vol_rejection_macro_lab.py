# -*- coding: utf-8 -*-
"""Cross-market state confirmation for causal high-vol rejection events."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_rejection_variant_lab import variants
from analysis.strategy_factory.high_vol_state_transition_lab import BASE_COST_BPS, SYMBOLS, build, selected, stats, values_at


TARGETS = (
    ("LONG", "long_sweep_flip_soft"),
    ("LONG", "long_sweep_flow_soft"),
    ("SHORT", "short_sweep_flow_soft"),
)
CONTEXTS = {
    "btc_down_delev": lambda b: (b.ret48 <= -0.005) & (b.oi48 <= -0.002),
    "btc_down_delev_sweep": lambda b: (b.ret48 <= -0.010) & (b.oi48 <= -0.002) & (b.low <= b.low48_prev) & (b.close > b.low48_prev),
    "btc_down_sweep": lambda b: (b.ret48 <= -0.005) & (b.low <= b.low48_prev) & (b.close > b.low48_prev),
    "btc_down": lambda b: b.ret48 <= -0.005,
    "btc_not_down": lambda b: b.ret48 >= -0.005,
    "btc_up": lambda b: b.ret48 >= 0,
    "btc_stable": lambda b: b.ret12.abs() <= 0.005,
    "btc_up_oi_stable": lambda b: (b.ret48 >= 0) & (b.oi48 <= 0.002),
}


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    btc = frames["BTC"]
    rows = []
    end = max(frame.index.max() for frame in frames.values())
    for side, name in TARGETS:
        for context_name, context_expr in CONTEXTS.items():
            for horizon in (48, 96, 288, 576):
                vals_all = []
                counts = {}
                context = context_expr(btc)
                for symbol, frame in frames.items():
                    if symbol == "BTC":
                        sig = variants(frame)[name][1] & context
                    else:
                        sig = variants(frame)[name][1] & context.reindex(frame.index, method="ffill").fillna(False)
                    ev = selected(frame, sig, horizon)
                    ev = ev[ev >= frame.index.max() - pd.Timedelta(days=270)]
                    vals = values_at(frame, ev, side, horizon)
                    vals_all.append(vals)
                    counts[symbol] = len(vals)
                pooled = pd.concat(vals_all).sort_index() if vals_all and any(not v.empty for v in vals_all) else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
                row = {"side": side, "mechanism": name, "context": context_name, "horizon_bars": horizon, "stats": stats(pooled), "last120": stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]), "holdout81d": stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]), "extra_cost_20bps": stats(pooled, extra_cost=20.0), "counts": counts}
                rows.append(row)
                if (row["stats"]["net_bps"] or -1e9) > 0 and (row["last120"]["net_bps"] or -1e9) > 0:
                    print(side, name, context_name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"], counts)
    rows.sort(key=lambda x: ((x["last120"]["net_bps"] or -1e12), (x["stats"]["net_bps"] or -1e12)), reverse=True)
    path = Path("analysis/reports/high_vol_rejection_macro_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for r in rows[:24]:
        print(r["side"], r["mechanism"], r["context"], "H" + str(r["horizon_bars"]), r["stats"]["trades"], round(r["stats"]["net_bps"] or 0, 1), round(r["last120"]["net_bps"] or 0, 1), round(r["holdout81d"]["net_bps"] or 0, 1), r["counts"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
