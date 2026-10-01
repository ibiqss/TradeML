# -*- coding: utf-8 -*-
"""Full-history 1H cross-asset state-transition scan for SOL/BTC/ETH."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.oi_mechanism_scan import build_frame  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
BASE_COST_BPS = 20.0


def selected(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    idx = frame.index[signal.fillna(False)]
    out = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(hours=horizon):
            out.append(ts)
            last = ts
    return pd.Index(out)


def values(frame: pd.DataFrame, ev: pd.Index, side: str, horizon: int) -> pd.Series:
    if len(ev) == 0:
        return pd.Series(dtype=float)
    direction = 1.0 if side == "LONG" else -1.0
    gross = ((frame.close.shift(-horizon) - frame.open.shift(-1)) / frame.open.shift(-1)) * 10000.0 * direction
    return gross.reindex(ev).dropna()


def stats(v: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = v.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {"trades": len(net), "net_bps": float(net.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((net > 0).mean()), "max_dd_bps": float((curve.cummax() - curve).max())}


def main() -> None:
    frames = {s: build_frame(s) for s in SYMBOLS}
    btc = frames["BTC"]
    rows = []
    for local in SYMBOLS:
        f = frames[local]
        hv = f.high_vol
        long_flush = hv & (f.ret4 <= -0.015) & (f.oi4 <= -0.005) & (f.close > f.low20_prev) & (f.close_location >= 0.60) & (f.oi1 >= -0.0015) & (f.flow >= 0)
        short_buildup = hv & (f.ret4 >= 0.015) & (f.oi4 >= 0.005) & (f.close < f.high20_prev) & (f.close_location <= 0.40) & (f.flow >= 0)
        for name, side, sig in (("long_flush_reclaim", "LONG", long_flush), ("short_buildup_reject", "SHORT", short_buildup)):
            for macro_name, macro in (("btc_up_or_flat", btc.ret4 >= -0.005), ("btc_up", btc.ret4 >= 0), ("btc_not_short_buildup", ~((btc.ret4 <= -0.010) & (btc.oi4 >= 0.005))), ("btc_down", btc.ret4 <= 0)):
                combined = sig & macro.reindex(f.index, method="ffill").fillna(False)
                for horizon in (8, 24):
                    end = f.index.max()
                    ev = selected(f, combined, horizon)
                    ev = ev[ev >= end - pd.Timedelta(days=900)]
                    v = values(f, ev, side, horizon)
                    row = {"local": local, "mechanism": name, "side": side, "macro": macro_name, "horizon_bars": horizon, "stats": stats(v), "last270": stats(v[v.index >= end - pd.Timedelta(days=270)] if not v.empty else v), "last120": stats(v[v.index >= end - pd.Timedelta(days=120)] if not v.empty else v), "extra_cost_20bps": stats(v, extra_cost=20.0)}
                    rows.append(row)
                    if (row["last270"]["net_bps"] or -1e9) > 0 and (row["last120"]["net_bps"] or -1e9) > 0:
                        print(local, name, macro_name, "H" + str(horizon), row["stats"], "R270", row["last270"], "R120", row["last120"])
    rows.sort(key=lambda x: (x["last120"]["net_bps"] or -1e12), reverse=True)
    path = Path("analysis/reports/high_vol_1h_cross_state_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:20]:
        print(row["local"], row["mechanism"], row["macro"], "H" + str(row["horizon_bars"]), row["stats"]["trades"], round(row["last270"]["net_bps"] or 0, 1), round(row["last120"]["net_bps"] or 0, 1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
