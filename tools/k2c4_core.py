"""One raw decision generator and one execution model for K2 and C4 (2026-10-12 review fix).

Research evaluation, the engine input and the forward ledger all use these two functions, so the strategy does not
change between them.

decisions(): causal. A decision at hour j uses only data known at j: a playbook setup occurred in the previous W
hours (i in [j-W, j-1]), and the trigger and confirmation hold at j. No future bars are required, so the newest
decisions appear as soon as their bar closes.
  K2 (SHORT): setup TSMOM <= -0.5, 72h return z >= 0.5, OI 72h z >= 0.5, funding z >= 0; W = 12;
      trigger close < previous 4h low; confirmation taker buy 4h < 0.5 and Coinbase premium z <= 0.
  C4 (direction d = sign TSMOM, |TSMOM| >= 0.5): setup 72h return z * d <= -1.5, perp CVD 72h z * d <= -0.5,
      OI 72h z >= 0; W = 12; trigger close beyond the previous 4h extreme in direction d (same d as the setup).
execute(): chronological over all decisions; one open position per coin across playbooks (C4 before K2 when both
fire on the same coin and hour); structural stop = 24h extreme at entry (LONG low / SHORT high), checked on later
hourly bars (fill at min/max(open, stop)); time exit after the playbook hold; 20 bps round trip; funding settled
while held. A position whose hold is not covered by the data is PENDING (marked at the last close).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COST = 0.002
WINDOW = 12
PRIORITY = {"C4": 0, "K2": 1}


def _recent(mask, w):
    """True at j when mask was true at some i in [j-w, j-1]."""
    m = pd.Series(np.nan_to_num(mask).astype(float))
    return (m.shift(1).rolling(w, min_periods=1).max().fillna(0).to_numpy() > 0)


def decisions(a, index, symbol, use=("K2", "C4")):
    c = a["close"]
    out = []
    with np.errstate(invalid="ignore"):
        tsm = np.nan_to_num(a["tsmom"])
        if "K2" in use:
            setup = (tsm <= -.5) & (a["ret_72h_z"] >= .5) & (a["oi_72h_z"] >= .5) & (a["funding_z"] >= 0)
            fire = _recent(setup, WINDOW) & (c < a["p4l"]) & (a["taker_buy_4h"] < .5) & (a["cb_premium_z"] <= 0)
            out += [("K2", j, -1.0) for j in np.flatnonzero(fire)]
        if "C4" in use:
            for d in (1.0, -1.0):
                setup = (tsm * d >= .5) & (a["r72_z"] * d <= -1.5) & (a["pcvd72_z"] * d <= -.5) & (a["oi72_z"] >= 0)
                trig = (c > a["p4h"]) if d > 0 else (c < a["p4l"])
                fire = _recent(setup, WINDOW) & trig
                out += [("C4", j, d) for j in np.flatnonzero(fire)]
    return [dict(playbook=p, symbol=symbol, j=int(j), time=index[j], side=side) for p, j, side in out]


def execute(items, hold, start=None):
    """items: list of (decision, arrays). Returns trades (TIME/STOP/PENDING) and skipped decisions."""
    items = sorted(items, key=lambda x: (x[0]["time"], PRIORITY[x[0]["playbook"]], x[0]["symbol"]))
    busy, trades, skipped = {}, [], 0
    for d, a in items:
        if start is not None and d["time"] < start:
            continue
        s, e, side = d["symbol"], d["j"], d["side"]
        if s in busy and e <= busy[s]:
            skipped += 1
            continue
        o, h, l, c = a["open"], a["high"], a["low"], a["close"]
        n = len(c)
        entry = c[e]
        stop = a["low24"][e] if side > 0 else a["high24"][e]
        if not (np.isfinite(entry) and np.isfinite(stop)):
            skipped += 1
            continue
        H = hold[d["playbook"]]
        status, k, price = "PENDING", min(e + H, n - 1), None
        for kk in range(e + 1, min(e + H, n - 1) + 1):
            if side > 0 and l[kk] <= stop:
                status, k, price = "STOP", kk, min(o[kk], stop)
                break
            if side < 0 and h[kk] >= stop:
                status, k, price = "STOP", kk, max(o[kk], stop)
                break
        if price is None:
            if e + H <= n - 1:
                status, k, price = "TIME", e + H, c[e + H]
            else:
                price = c[k]
        paid = float(np.nansum(a["fund_hourly"][e + 1:k + (status != "STOP")]))  # a stop inside bar k exits before the settlement at k's close
        net = side * (price / entry - 1) - COST - side * paid
        busy[s] = k if status != "PENDING" else n
        trades.append(dict(playbook=d["playbook"], symbol=s, side=side, j=e, exit_j=k, entry_time=d["time"], status=status,
                           entry=float(entry), stop=float(stop), exit=float(price), net=float(net)))
    return trades, skipped
