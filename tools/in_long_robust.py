"""IN_LONG as the trio's bull sleeve — robustness over the 6 context / hold variants (post-hoc candidate check).

Plan: analysis/reports/gamma_20261018/PLAN_in_long_robust.md (written before these results).
Usage: python tools/in_long_robust.py OUT_DIR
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
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import money_flow as mf  # noqa: E402
import options_edge as oe  # noqa: E402


def in_long(lab, FE, ctx, hold):
    grid = lab.grid
    parts, expo = [], []
    for s in ca.REF:
        F = FE[s]
        sig = pd.Series(mf.signal("IN_LONG", F), index=grid)
        if ctx == "MACRO":
            sig = sig.where(F.STAB > 0, 0.0)
        elif ctx == "TREND":
            sig = sig.where(sig == F.TS, 0.0)
        sv, dec = sig.to_numpy(), (grid.hour % 4 == 0)
        w = np.zeros(len(grid))
        i, n = 0, len(grid)
        while i < n:
            if dec[i] and sv[i] > 0 and grid[i] >= sr.START:
                w[i + 1:min(i + hold + 1, n)] = 1 / 3
                i += hold
            else:
                i += 1
        held = pd.Series(w, index=grid)
        r = held * F["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * mf.COST - held * F["fund"].fillna(0.0)
        parts.append(s20.win(r.groupby(r.index.floor("D")).sum(), sr.START, sr.END))
        expo.append(float((held[(grid >= sr.START) & (grid < sr.END)] > 0).mean()))
    return pd.concat(parts, axis=1).fillna(0).sum(axis=1), round(float(np.mean(expo)), 3)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    parts = []
    for s in ca.REF:
        f = lab.fr[s]
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        w = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        parts.append(s20.win(n, sr.START, sr.END))
    T = pd.concat(parts, axis=1).fillna(0).sum(axis=1).reindex(M.index).fillna(0.0)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    K = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(M.index).fillna(0.0)
    FE = {s: mf.features(s, lab) for s in ca.REF}

    def trio(bull):
        X = pd.DataFrame(dict(CROWD=M, K2C4=K, BULL=bull.reindex(M.index))).fillna(0.0)
        sel = X[X.index < s20.SEL1]
        w = {k: 1 / sel[k].std() for k in X}
        tot = sum(w.values())
        x = sum(X[k] * w[k] / tot for k in X)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        xs = x[x.index < s20.SEL1]
        p = s20.periods(x)
        return dict(**p, halves=[round(oe.sh(xs[xs.index < oe.HALF]), 2), round(oe.sh(xs[xs.index >= oe.HALF]), 2)],
                    yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)}, weights={k: round(w[k] / tot, 3) for k in w},
                    corr_bull_sel={k: round(float(sel["BULL"].corr(sel[k])), 2) for k in ("CROWD", "K2C4")})

    base = trio(T)
    series = dict(CROWD=M, K2C4=K, TREND_LONG=T)
    res = dict(schema_version="in_long_robust_v1", status="POSTHOC_CANDIDATE_CHECK", trio_TREND_LONG=base, variants={})
    print(f"trio TREND_LONG sel {base['selection']['sharpe']} 11m {base['test']['sharpe']} ({base['test']['total_pct']}%) yearly {base['yearly']}", flush=True)
    for ctx in ("BASE", "TREND", "MACRO"):
        for hold in (24, 72):
            sl, ex = in_long(lab, FE, ctx, hold)
            series[f"IN_LONG_{ctx}_{hold}h"] = sl.reindex(M.index).fillna(0.0)
            r = trio(sl)
            mix = trio(0.5 * sl / sl[sl.index < s20.SEL1].std() + 0.5 * T / T[T.index < s20.SEL1].std())
            key = f"{ctx}|{hold}h"
            res["variants"][key] = dict(sleeve=s20.periods(sl), exposure=ex, trio=r, trio_with_trend_mix=mix,
                                        d_sel=round(r["selection"]["sharpe"] - base["selection"]["sharpe"], 2), d_11m=round(r["test"]["sharpe"] - base["test"]["sharpe"], 2))
            v = res["variants"][key]
            print(f"{key:9s} expo {ex} sleeve sel {v['sleeve']['selection']['sharpe']} 11m {v['sleeve']['test']['sharpe']} | trio sel {r['selection']['sharpe']} (d {v['d_sel']}) "
                  f"halves {r['halves']} 11m {r['test']['sharpe']} (d {v['d_11m']}, {r['test']['total_pct']}%) 3m {r['last3m'].get('total_pct')}% dd {r['selection']['max_dd_pct']} "
                  f"| yearly {r['yearly']} | +trend mix sel {mix['selection']['sharpe']} 11m {mix['test']['sharpe']}", flush=True)
    pd.DataFrame(series).to_parquet(out / "in_long_robust_series.parquet")  # daily series for re-evaluation (2026-10-19 gate audit)
    V = res["variants"]
    ok_yr = all(V["MACRO|72h"]["trio"]["yearly"][y] >= base["yearly"][y] - 0.5 for y in base["yearly"])
    res["candidate"] = bool(all(V[k]["d_sel"] >= 0.05 and V[k]["d_11m"] >= 0 for k in ("BASE|72h", "TREND|72h"))
                            and sum(V[k]["d_sel"] > 0 for k in V) >= 4 and ok_yr)
    print("paper candidate", res["candidate"], "| yearly rule", ok_yr, flush=True)
    (out / "in_long_robust.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
