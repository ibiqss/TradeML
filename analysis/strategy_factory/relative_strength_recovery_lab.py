# -*- coding: utf-8 -*-
"""Cross-asset relative-strength liquidation recovery lab.

The mechanism is intentionally sequential: broad BTC deleveraging provides the
market-wide shock, the local coin reclaims with stabilising OI/flow, and its
relative return versus BTC turns positive before entry.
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
    mechanisms,
    selected,
    values_at,
)


HORIZONS = (96, 288, 576)


def stats(v: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = v.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {"trades": len(net), "net_bps": float(net.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((net > 0).mean()), "max_dd_bps": float((curve.cummax() - curve).max())}


def candidate_signals(local: pd.DataFrame, btc: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    b = btc.reindex(local.index, method="ffill")
    core_long = mechanisms(local)["long_flush_reclaim_core"][1]
    core_short = mechanisms(local)["short_cover_reject_core"][1]
    rel12 = local.ret12 - b.ret12
    rel48 = local.ret48 - b.ret48
    market_down_delev = (b.ret48 <= -0.010) & (b.oi48 <= -0.005)
    market_down = b.ret48 <= -0.005
    market_stable = (b.ret12 >= 0) & (b.oi12 >= -0.0015)
    market_up_cover = (b.ret48 >= 0.010) & (b.oi48 <= -0.005)
    market_up = b.ret48 >= 0.005
    local_strong = rel12 >= 0.002
    local_strong48 = rel48 >= 0.005
    local_weak = rel12 <= -0.002
    local_weak48 = rel48 <= -0.005
    return {
        "long_market_delev_relative": ("LONG", core_long & market_down_delev & local_strong),
        "long_market_delev_relative_strict": ("LONG", core_long & market_down_delev & market_stable & local_strong & local_strong48),
        "long_market_down_relative": ("LONG", core_long & market_down & local_strong),
        "long_market_down_relative_flow": ("LONG", core_long & market_down & market_stable & local_strong & (local.flow12 >= 0.02)),
        "short_market_cover_relative": ("SHORT", core_short & market_up_cover & local_weak),
        "short_market_cover_relative_strict": ("SHORT", core_short & market_up_cover & market_stable & local_weak & local_weak48),
        "short_market_up_relative": ("SHORT", core_short & market_up & local_weak),
    }


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    rows = []
    for local in ("SOL", "ETH"):
        for name, (side, signal) in candidate_signals(frames[local], frames["BTC"]).items():
            for horizon in HORIZONS:
                end = frames[local].index.max()
                ev = selected(frames[local], signal, horizon)
                ev = ev[ev >= end - pd.Timedelta(days=270)]
                vals = values_at(frames[local], ev, side, horizon)
                r120 = vals[vals.index >= end - pd.Timedelta(days=120)] if not vals.empty else vals
                hold = vals[vals.index >= end - pd.Timedelta(days=81)] if not vals.empty else vals
                row = {"local": local, "mechanism": name, "side": side, "horizon_bars": horizon, "stats": stats(vals), "last120": stats(r120), "holdout81d": stats(hold), "extra_cost_20bps": stats(vals, extra_cost=20.0)}
                rows.append(row)
                if (row["stats"]["net_bps"] or -1e9) > 0 or (row["last120"]["net_bps"] or -1e9) > 0:
                    print(local, name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"])
    rows.sort(key=lambda x: (x["last120"]["net_bps"] or -1e12), reverse=True)
    path = Path("analysis/reports/relative_strength_recovery_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "reference": "BTC", "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:20]:
        print(row["local"], row["mechanism"], "H" + str(row["horizon_bars"]), row["stats"]["trades"], round(row["stats"]["net_bps"] or 0, 1), round(row["last120"]["net_bps"] or 0, 1), round(row["holdout81d"]["net_bps"] or 0, 1), round(row["stats"]["pf"] or 0, 3))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
