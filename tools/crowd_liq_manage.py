"""CROWD-F1 managed with liquidations inside the position: L-ADD (crowd-side flush + stubborn crowd -> x1.5), L-EXIT (flush + OI collapse + crowd neutral -> flat).

Plan: analysis/reports/liquidations_20261018/PLAN_crowd_liq_manage.md (commit 6a826547, written before results).
Book = CROWD-F1 daily book (crowd_economics.coin_book, maker) + an hourly delta book for the rule's position changes (taker 5.5 bps / side + funding).
Usage: python tools/crowd_liq_manage.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import liquidations_edge as le  # noqa: E402
from liquidation_sleeves import sh  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK = 0.00018, 0.0005
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    base_parts, delta = [], {"L-ADD": [], "L-EXIT": []}
    counts = {"L-ADD": 0, "L-EXIT": 0}
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        base_parts.append(n)
        pos = (w / 3).reindex(grid).ffill().fillna(0.0)  # position decided at 00:00, held until the next 00:00
        L = le.hourly_liq(s)
        k, _ = le.bars(s)
        lq = L.reindex(k.index)
        r = k["close"] / k["open"] - 1
        sig = r.shift(1).rolling(720, min_periods=240).std()
        hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        long_flush = (hl & (r <= -1.5 * sig)).fillna(False)
        short_flush = (hs & (r >= 1.5 * sig)).fillna(False)
        t_known = k.index + pd.Timedelta(hours=1)
        lf = pd.Series(long_flush.to_numpy(), index=t_known).reindex(grid).fillna(False).astype(bool)
        sf = pd.Series(short_flush.to_numpy(), index=t_known).reindex(grid).fillna(False).astype(bool)
        cz = f["global_ls_z"]
        m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest"])
        m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
        oi = cc.known(m.sort_index()["sum_open_interest"].astype(float).replace(0.0, np.nan).dropna(), grid)
        oiz = cc.z(np.log(oi / oi.shift(1)).replace([np.inf, -np.inf], np.nan))
        crowd_side = -np.sign(pos)                           # +1 crowd long (we short), -1 crowd short (we long)
        flush_crowd = ((crowd_side > 0) & lf) | ((crowd_side < 0) & sf)
        cz_side = cz * crowd_side                            # crowd z measured in the crowd's own direction
        ev = {"L-ADD": flush_crowd & (cz_side >= 0.5), "L-EXIT": flush_crowd & (oiz <= -1) & (cz_side < 0.25)}
        day_of = grid.floor("D")
        ret = f["close"].pct_change(fill_method=None).fillna(0.0)
        fund = f["fund_hourly"].fillna(0.0)
        for name, e in ev.items():
            e = e & (grid >= le.D0) & (grid < le.END) & (pos != 0)
            # from the event time until the next 00:00 (same UTC day as the event's known time)
            ns = pd.Series(np.where(e.to_numpy(), grid.asi8, np.nan), index=grid)
            first = ns.groupby(day_of).transform("min").to_numpy()  # first event of that day (ns since epoch)
            active = np.isfinite(first) & (grid.asi8 >= np.nan_to_num(first, nan=np.inf))
            mult = 0.5 if name == "L-ADD" else -1.0
            d = pd.Series(np.where(active, mult, 0.0), index=grid) * pos
            held = d.shift(1).fillna(0.0)
            pnl = held * ret - held * fund - d.diff().abs().fillna(0.0) * le.COST
            delta[name].append(pnl.groupby(pnl.index.floor("D")).sum())
            counts[name] += int(e.groupby(day_of).any().sum())
    win = (days >= le.D0) & (days < le.END)
    B = pd.concat(base_parts, axis=1).fillna(0).sum(axis=1).reindex(days[win]).fillna(0.0)
    kur, tst = B.index < le.SPLIT, B.index >= le.SPLIT
    res = dict(schema_version="crowd_liq_manage_v1", plan="analysis/reports/liquidations_20261018/PLAN_crowd_liq_manage.md",
               base=dict(KURMA=round(sh(B[kur]), 2), TEST=round(sh(B[tst]), 2), KURMA_pct=round(float(B[kur].sum() * 100), 1), TEST_pct=round(float(B[tst].sum() * 100), 1)),
               event_days=counts, rules={})
    for name, parts in delta.items():
        D = pd.concat(parts, axis=1).fillna(0).sum(axis=1).reindex(B.index).fillna(0.0)
        x = B + D
        if name == "L-ADD":
            x = x * (B[kur].std() / x[kur].std())
        r = dict(KURMA=round(sh(x[kur]), 2), TEST=round(sh(x[tst]), 2), KURMA_pct=round(float(x[kur].sum() * 100), 1), TEST_pct=round(float(x[tst].sum() * 100), 1),
                 delta_pct=dict(KURMA=round(float(D[kur].sum() * 100), 2), TEST=round(float(D[tst].sum() * 100), 2)))
        r["accepted"] = bool(r["KURMA"] >= res["base"]["KURMA"] + 0.05 and r["TEST"] >= res["base"]["TEST"] + 0.05)
        res["rules"][name] = r
    print("base", res["base"], "| event days", counts, flush=True)
    for k_, r in res["rules"].items():
        print(k_, r, flush=True)
    (out / "crowd_liq_manage.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
