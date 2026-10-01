# -*- coding: utf-8 -*-
"""Cross-asset regime confirmation for high-vol state transitions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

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


HORIZONS = (96, 288)


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    btc = frames["BTC"]
    rows = []
    for local in ("SOL", "ETH", "BTC"):
        frame = frames[local]
        for name, (side, sig) in mechanisms(frame).items():
            if not (name.startswith("long_") or name.startswith("short_")):
                continue
            for macro_name, macro_ok in (
                ("btc_up_or_flat", btc.ret48 >= -0.005),
                ("btc_up", btc.ret48 >= 0),
                ("btc_not_short_buildup", ~((btc.ret48 <= -0.010) & (btc.oi48 >= 0.005))),
                ("btc_down", btc.ret48 <= 0),
            ):
                context = macro_ok.reindex(frame.index, method="ffill")
                combined = sig & context.fillna(False)
                for horizon in HORIZONS:
                    end = frame.index.max()
                    ev = selected(frame, combined, horizon)
                    ev = ev[ev >= end - pd.Timedelta(days=270)]
                    vals = values_at(frame, ev, side, horizon)
                    r120 = vals[vals.index >= end - pd.Timedelta(days=120)] if not vals.empty else vals
                    hold = vals[vals.index >= end - pd.Timedelta(days=81)] if not vals.empty else vals
                    row = {"local": local, "mechanism": name, "side": side, "macro": macro_name, "horizon_bars": horizon, "stats": stats(vals), "last120": stats(r120), "holdout81d": stats(hold), "extra_cost_20bps": stats(vals, extra_cost=20.0)}
                    rows.append(row)
                    if (row["last120"]["net_bps"] or -1e9) > 0 and (row["stats"]["net_bps"] or -1e9) > 0:
                        print(local, name, macro_name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"])
    rows.sort(key=lambda x: (x["last120"]["net_bps"] or -1e12), reverse=True)
    path = Path("analysis/reports/high_vol_cross_asset_confirmation_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:20]:
        print(row["local"], row["mechanism"], row["macro"], "H" + str(row["horizon_bars"]), row["stats"]["trades"], round(row["stats"]["net_bps"] or 0, 1), round(row["last120"]["net_bps"] or 0, 1), round(row["holdout81d"]["net_bps"] or 0, 1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
