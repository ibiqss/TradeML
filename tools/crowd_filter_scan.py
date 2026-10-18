"""Which CROWD decision days (coin-day with a position) lose? Selection period ONLY (2022-03 -> 2025-10); the last 11 months stay closed for a
pre-registered filter test. Descriptive scan, output feeds a plan, not a rule.

Unit: coin-day where the 00:00 decision holds a position; outcome = that coin's net (P3 maker, real fees) over the next 24h, equity terms;
plus whether the trade (run) it belongs to ended within 3 days and whether it ended as a >= 1 sigma move against us.
Features at the decision: |z24| (crowd extremity), z slope = change of z24 over the last 24h in the crowd's direction (building > 0 / fading < 0),
run age (days in the position), 200-day regime (with / against), TSMOM agreement, funding z in our direction, OI 24h z, last-24h return in our direction,
vol regime rv7/rv90.
Usage: python tools/crowd_filter_scan.py OUT_DIR
"""
from __future__ import annotations

import json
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK = 0.00018, 0.0005
    lab = sr.Lab()
    days = lab.days
    rows = []
    trades = pd.read_csv(ROOT / "analysis/reports/loss_postmortem_20261018/raw/crowd_trades.csv", parse_dates=["start", "end"])
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        n = s20.win(n, sr.START, s20.SEL1)
        cd = f["close"].reindex(days)
        sma = cd.rolling(200, min_periods=150).mean()
        z = f["z24"]
        side = np.sign(w)
        age = side.groupby((side != side.shift()).cumsum()).cumcount() + 1
        tr = trades[trades.coin == s]
        for d in n.index:
            sd = side.get(d, 0.0)
            if sd == 0 or not np.isfinite(n.get(d, np.nan)):
                continue
            crowd = -sd
            z0, zp = z.get(d, np.nan), z.get(d - pd.Timedelta(hours=24), np.nan)
            run = tr[(tr.start <= d) & (tr.end >= d)]
            rows.append(dict(coin=s, day=d, pnl=float(n[d]), z_abs=float(z0 * crowd), z_slope=float((z0 - zp) * crowd), age=int(age[d]),
                             with_ma200=bool((cd[d] > sma[d]) == (sd > 0)) if np.isfinite(sma[d]) else None,
                             trend=float(np.sign(f["tsmom"].get(d, np.nan)) * sd), funding=float(f["funding_z"].get(d, np.nan) * sd),
                             oi72=float(f["oi_72h_z"].get(d, np.nan)), ret72=float(f["ret_72h"].get(d, np.nan) * sd), vol=float(f["rv7_rv90"].get(d, np.nan)),
                             run_short=bool(run.days.iloc[0] <= 3) if len(run) else None,
                             run_trend_against=bool(run.move_in_sigma.iloc[0] <= -1) if len(run) else None))
    D = pd.DataFrame(rows)
    D = D[D.day >= pd.Timestamp("2022-03-01", tz="UTC")]
    res = dict(schema_version="crowd_filter_scan_v1", status="DESCRIPTIVE_SELECTION_ONLY", n_days=len(D), mean_bps=round(float(D.pnl.mean() * 1e4), 2),
               short_run_share=round(float(D.run_short.mean()), 3), trend_against_share=round(float(D.run_trend_against.mean()), 3), by={})
    specs = dict(z_abs=[0.5, 0.75, 1.0, 1.5, 99], z_slope=[-99, -0.3, 0, 0.3, 99], age=[0, 1, 2, 4, 8, 999], funding=[-99, -1, 0, 1, 99],
                 oi72=[-99, -1, 0, 1, 99], ret72=[-99, -0.05, 0, 0.05, 99], vol=[0, 0.7, 1.0, 1.4, 99])
    for col, bins in specs.items():
        g = D.groupby(pd.cut(D[col], bins), observed=True)
        res["by"][col] = {str(k): dict(days=int(len(v)), bps=round(float(v.pnl.mean() * 1e4), 1), t=round(float(v.pnl.mean() / v.pnl.std() * np.sqrt(len(v))), 2),
                                       short_run=round(float(v.run_short.mean()), 2), trend_against=round(float(v.run_trend_against.mean()), 2)) for k, v in g}
    for col in ("with_ma200", "trend", "coin"):
        g = D.groupby(col)
        res["by"][col] = {str(k): dict(days=int(len(v)), bps=round(float(v.pnl.mean() * 1e4), 1), t=round(float(v.pnl.mean() / v.pnl.std() * np.sqrt(len(v))), 2),
                                       short_run=round(float(v.run_short.mean()), 2), trend_against=round(float(v.run_trend_against.mean()), 2)) for k, v in g}
    print(f"selection coin-days {res['n_days']}, mean {res['mean_bps']} bps; in short runs {res['short_run_share']}, in trend-against runs {res['trend_against_share']}", flush=True)
    for col, v in res["by"].items():
        print(f"\n{col}:", flush=True)
        for k, x in v.items():
            print(f"   {k:16s} {x}", flush=True)
    (out / "crowd_filter_scan.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
