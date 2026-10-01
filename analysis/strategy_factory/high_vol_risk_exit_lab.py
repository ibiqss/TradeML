# -*- coding: utf-8 -*-
"""Mechanistic stop/target exit test for high-vol state transitions."""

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
)


HORIZON = 288
ATR_MULT = 0.50
RR_VALUES = (1.0, 1.5)


def simulate(frame: pd.DataFrame, events: pd.Index, side: str, rr: float, macro: pd.Series | None = None) -> pd.Series:
    values = []
    for ts in events:
        if macro is not None and not bool(macro.reindex([ts], method="ffill").iloc[0]):
            continue
        loc = frame.index.get_loc(ts)
        if isinstance(loc, slice) or loc + HORIZON + 1 >= len(frame):
            continue
        entry = float(frame.open.iloc[loc + 1])
        atr = float(frame.atr48.iloc[loc])
        if not np.isfinite(entry) or not np.isfinite(atr) or atr <= 0:
            continue
        if side == "SHORT":
            stop = float(frame.high.iloc[loc]) + ATR_MULT * atr
            risk = max(stop - entry, entry * 0.001)
            target = entry - rr * risk
        else:
            stop = float(frame.low.iloc[loc]) - ATR_MULT * atr
            risk = max(entry - stop, entry * 0.001)
            target = entry + rr * risk
        window = frame.iloc[loc + 1 : loc + HORIZON + 1]
        exit_price = float(frame.close.iloc[loc + HORIZON])
        reason = "time"
        for _, bar in window.iterrows():
            high, low = float(bar.high), float(bar.low)
            if side == "SHORT":
                # Conservative same-bar ambiguity: stop wins over target.
                if high >= stop:
                    exit_price, reason = stop, "stop"
                    break
                if low <= target:
                    exit_price, reason = target, "target"
                    break
            else:
                if low <= stop:
                    exit_price, reason = stop, "stop"
                    break
                if high >= target:
                    exit_price, reason = target, "target"
                    break
        gross = ((entry - exit_price) / entry) * 10000.0 if side == "SHORT" else ((exit_price - entry) / entry) * 10000.0
        values.append((ts, gross, reason))
    if not values:
        return pd.Series(dtype=float)
    out = pd.DataFrame(values, columns=["timestamp", "gross", "reason"]).set_index("timestamp")
    return out["gross"]


def stats(v: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = v.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {"trades": len(net), "net_bps": float(net.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((net > 0).mean()), "max_dd_bps": float((curve.cummax() - curve).max())}


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    btc = frames["BTC"]
    rows = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        for mechanism_name, (side, signal) in mechanisms(frame).items():
            if mechanism_name not in {"short_buildup_reject", "short_cover_reject_funding", "long_flush_reclaim_core"}:
                continue
            for macro_name, macro in (("none", None), ("btc_up_or_flat", btc.ret48 >= -0.005), ("btc_up", btc.ret48 >= 0)):
                for rr in RR_VALUES:
                    end = frame.index.max()
                    ev = selected(frame, signal, HORIZON)
                    ev = ev[ev >= end - pd.Timedelta(days=270)]
                    vals = simulate(frame, ev, side, rr, macro=macro)
                    r120 = vals[vals.index >= end - pd.Timedelta(days=120)] if not vals.empty else vals
                    hold = vals[vals.index >= end - pd.Timedelta(days=81)] if not vals.empty else vals
                    row = {"symbol": symbol, "mechanism": mechanism_name, "side": side, "macro": macro_name, "rr": rr, "stats": stats(vals), "last120": stats(r120), "holdout81d": stats(hold), "extra_cost_20bps": stats(vals, extra_cost=20.0)}
                    rows.append(row)
                    if (row["stats"]["net_bps"] or -1e9) > 0 and (row["last120"]["net_bps"] or -1e9) > 0:
                        print(symbol, mechanism_name, macro_name, "RR", rr, row["stats"], "R120", row["last120"], "hold", row["holdout81d"])
    rows.sort(key=lambda x: (x["last120"]["net_bps"] or -1e12), reverse=True)
    path = Path("analysis/reports/high_vol_risk_exit_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "horizon_bars": HORIZON, "atr_stop_mult": ATR_MULT, "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:20]:
        print(row["symbol"], row["mechanism"], row["macro"], "RR", row["rr"], row["stats"]["trades"], round(row["stats"]["net_bps"] or 0, 1), round(row["last120"]["net_bps"] or 0, 1), round(row["holdout81d"]["net_bps"] or 0, 1), round(row["stats"]["pf"] or 0, 3))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
