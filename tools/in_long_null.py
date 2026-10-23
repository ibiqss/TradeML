"""Gate audit amendment D2 (analysis/reports/audit_20261019/PLAN_gates.md): does IN_LONG's timing add to the portfolio, or only being long
in those months? Each IN_LONG trade is moved to a random 4-hour decision time of the same coin and month (same hold, same count); the
TREND_LONG mix is rebuilt and its full-period Sharpe gain over the trio (CROWD + K2C4 + TREND_LONG) compared with the real one.
Also reported: a timing-free regime leg (long 1/3 per coin whenever the stablecoin 14-day growth > 0).
Usage: python tools/in_long_null.py OUT_DIR [--reps 300]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import in_long_robust as ir  # noqa: E402
import money_flow as mf  # noqa: E402

A = math.sqrt(365)


def sharpe(x):
    return float(x.mean() / x.std() * A)


def entries(F, grid, ctx, hold):
    """Entry indices exactly as in_long_robust.in_long."""
    sig = pd.Series(mf.signal("IN_LONG", F), index=grid)
    if ctx == "MACRO":
        sig = sig.where(F.STAB > 0, 0.0)
    elif ctx == "TREND":
        sig = sig.where(sig == F.TS, 0.0)
    sv, dec = sig.to_numpy(), (grid.hour % 4 == 0)
    out, i, n = [], 0, len(grid)
    while i < n:
        if dec[i] and sv[i] > 0 and grid[i] >= sr.START:
            out.append(i)
            i += hold
        else:
            i += 1
    return out


def sleeve(F, grid, ent, hold):
    w = np.zeros(len(grid))
    for i in ent:
        w[i + 1:min(i + hold + 1, len(grid))] = 1 / 3
    held = pd.Series(w, index=grid)
    r = held * F["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * mf.COST - held * F["fund"].fillna(0.0)
    return s20.win(r.groupby(r.index.floor("D")).sum(), sr.START, sr.END)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 300
    raw = pd.read_parquet(out / "in_long_robust_series.parquet")
    lab = sr.Lab()
    grid = lab.grid
    FE = {s: mf.features(s, lab) for s in ca.REF}
    X = raw[["CROWD", "K2C4", "TREND_LONG"]]
    sel = X.index < s20.SEL1

    def eqr(df):
        w = {c: 1 / df.loc[sel, c].std() for c in df}
        tot = sum(w.values())
        return sum(df[c] * w[c] / tot for c in df)
    trio = eqr(X)
    T = X["TREND_LONG"]

    def gain(sl):
        sl = sl.reindex(X.index).fillna(0.0)
        mix = 0.5 * sl / sl[sel].std() + 0.5 * T / T[sel].std()
        P = eqr(pd.DataFrame(dict(C=X["CROWD"], K=X["K2C4"], M=mix)))
        P = P * (trio.std() / P.std())
        return sharpe(P) - sharpe(trio)

    rng = np.random.default_rng(20261023)
    dec_idx = np.flatnonzero((grid.hour % 4 == 0) & (grid >= sr.START) & (grid < sr.END - pd.Timedelta(hours=73)))
    month = grid[dec_idx].to_period("M")
    pools = {m: dec_idx[month == m] for m in month.unique()}
    res = dict(schema_version="in_long_null_v1", reps=reps, rows={})
    for ctx in ("BASE", "TREND", "MACRO"):
        for hold in (24, 72):
            ent = {s: entries(FE[s], grid, ctx, hold) for s in ca.REF}
            real = pd.concat([sleeve(FE[s], grid, ent[s], hold) for s in ca.REF], axis=1).fillna(0).sum(axis=1)
            g_real = gain(real)
            null = []
            for _ in range(reps):
                parts = []
                for s in ca.REF:
                    moved = sorted(int(rng.choice(pools[grid[i].to_period("M")])) if grid[i].to_period("M") in pools else i for i in ent[s])
                    parts.append(sleeve(FE[s], grid, moved, hold))
                null.append(gain(pd.concat(parts, axis=1).fillna(0).sum(axis=1)))
            null = np.array(null)
            key = f"{ctx}|{hold}h"
            res["rows"][key] = dict(trades=sum(len(v) for v in ent.values()), gain_real=round(g_real, 3), gain_null_median=round(float(np.median(null)), 3),
                                    gain_null_p95=round(float(np.quantile(null, 0.95)), 3), p=round(float((null >= g_real).mean()), 3))
            print(key, res["rows"][key], flush=True)
    reg = []
    for s in ca.REF:
        F = FE[s]
        held = pd.Series(np.where(F.STAB.shift(1) > 0, 1 / 3, 0.0), index=grid)  # decided on the last known value, held the next bar
        r = held * F["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * mf.COST - held * F["fund"].fillna(0.0)
        reg.append(s20.win(r.groupby(r.index.floor("D")).sum(), sr.START, sr.END))
    reg = pd.concat(reg, axis=1).fillna(0).sum(axis=1)
    res["regime_STAB_long"] = dict(sharpe=round(sharpe(reg.reindex(X.index).fillna(0.0)), 2), gain_mix_vs_trio=round(gain(reg), 3))
    print("regime STAB>0 long", res["regime_STAB_long"], flush=True)
    (out / "in_long_null.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
