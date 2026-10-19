"""Liquidation x crowd x funding combinations C1 (re-loading -> continuation), C2 (capitulation -> reversal), C3 (squeeze fuel -> continuation).

Plan: analysis/reports/liquidations_20261018/PLAN_liquidation_combos.md (commit 0dcd72ea, written before results). Event = LQ1b trigger.
C1 combinations (plan amendment, commit 380b654e): --c1 runs C1, C1a (|crowd z| >= 1), C1b (event-hour OI z >= 0.5), C1c (TSMOM agrees) + CROWD overlap.
Usage: python tools/liquidation_combos.py OUT_DIR [--c1]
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
import crowd_stack_robust as sr  # noqa: E402
import liquidations_edge as le  # noqa: E402

HOLD = 24


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    rng = np.random.default_rng(20261020)
    coins = {}
    for s in ca.REF:
        L = le.hourly_liq(s)
        k, fund = le.bars(s)
        lq = L.reindex(k.index)
        r = k["close"] / k["open"] - 1
        sig = r.shift(1).rolling(720, min_periods=240).std()
        hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        long_flush = (hl & (r <= -1.5 * sig)).to_numpy()
        short_flush = (hs & (r >= 1.5 * sig)).to_numpy()
        f = lab.fr[s]
        close_t = k.index + pd.Timedelta(hours=1)  # known at the event bar's close
        cz = f["global_ls_z"].reindex(close_t).to_numpy()
        fz = f["funding_z"].reindex(close_t).to_numpy()
        ts = np.sign(f["tsmom"].reindex(close_t).to_numpy())
        m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest"])
        m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
        oi = cc.known(m.sort_index()["sum_open_interest"].astype(float).replace(0.0, np.nan).dropna(), lab.grid)
        oiz = cc.z(np.log(oi / oi.shift(1)).replace([np.inf, -np.inf], np.nan)).reindex(close_t).to_numpy()
        with np.errstate(invalid="ignore"):
            rules = {
                "C1": np.where(long_flush & (cz >= 0.5), -1.0, np.where(short_flush & (cz <= -0.5), 1.0, 0.0)),
                "C2": np.where(long_flush & (cz <= -0.5), 1.0, np.where(short_flush & (cz >= 0.5), -1.0, 0.0)),
                "C3": np.where(short_flush & (fz <= 0), 1.0, np.where(long_flush & (fz >= 0), -1.0, 0.0)),
            }
            c1 = rules["C1"]
            rules["C1a"] = np.where(np.abs(cz) >= 1.0, c1, 0.0)
            rules["C1b"] = np.where(oiz >= 0.5, c1, 0.0)
            rules["C1c"] = np.where(ts == c1, c1, 0.0)
        o = k["open"].to_numpy()
        fc = np.concatenate([[0.0], np.cumsum(fund.to_numpy())])

        def net(i, sd, o=o, fc=fc):
            e, x = i + 1, i + 1 + HOLD
            if x >= len(o) or not (np.isfinite(o[e]) and np.isfinite(o[x])):
                return np.nan
            return sd * (o[x] / o[e] - 1) - 2 * le.COST - sd * (fc[x] - fc[e])
        idx = k.index
        cand = np.flatnonzero((idx >= le.D0) & (idx <= le.END - pd.Timedelta(hours=HOLD + 2)))
        months = idx[cand].to_period("M")
        coins[s] = dict(rules=rules, net=net, idx=idx, by_month={m: cand[months == m] for m in months.unique()},
                        events=dict(long_flush=int(long_flush[(idx >= le.D0)].sum()), short_flush=int(short_flush[(idx >= le.D0)].sum())))
    res = dict(schema_version="liquidation_combos_v1", plan="analysis/reports/liquidations_20261018/PLAN_liquidation_combos.md",
               events={s: c["events"] for s, c in coins.items()}, rules={})
    pv = {}
    rule_set = ("C1a", "C1b", "C1c") if "--c1" in sys.argv else ("C1", "C2", "C3")
    all_trades = {}
    for rule in rule_set + (("C1",) if "--c1" in sys.argv else ()):
        trades = []
        for s, c in coins.items():
            side, idx, busy = c["rules"][rule], c["idx"], -1
            for i in np.flatnonzero(side != 0):
                if idx[i] < le.D0 or idx[i] > le.END - pd.Timedelta(hours=HOLD + 2) or i < busy:
                    continue
                v = c["net"](i, side[i])
                if np.isfinite(v):
                    trades.append(dict(coin=s, t=idx[i], side=side[i], net=v))
                    busy = i + 1 + HOLD
        T = pd.DataFrame(trades)
        all_trades[rule] = T
        if rule not in rule_set:
            continue
        row = {}
        for per, a, b in (("KURMA", le.D0, le.SPLIT), ("TEST", le.SPLIT, le.END), ("BOTH", le.D0, le.END)):
            x = T[(T.t >= a) & (T.t < b)] if len(T) else T
            if len(x) == 0:
                row[per] = dict(n=0)
                continue
            null = []
            for _ in range(300):
                vals = [coins[q.coin]["net"](int(rng.choice(coins[q.coin]["by_month"][pd.Period(q.t, "M")])), q.side) for q in x.itertuples()]
                null.append(np.nanmean(vals))
            row[per] = dict(n=len(x), long=int((x.side > 0).sum()), short=int((x.side < 0).sum()), bps=round(float(x.net.mean() * 1e4), 1),
                            t=round(le.tclust(x.net.to_numpy(), x.t), 2), null_bps=round(float(np.mean(null) * 1e4), 1),
                            p=round(float(np.mean(np.array(null) >= x.net.mean())), 3), win=round(float((x.net > 0).mean()), 2))
        pv[rule] = row["BOTH"].get("p", 1.0)
        res["rules"][rule] = row
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, k_ in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k_]))
        r = res["rules"][k_]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(all(r[p].get("n", 0) >= 15 and r[p].get("bps", -1) > 0 and r[p].get("bps", -1) > r[p].get("null_bps", 9e9) for p in ("KURMA", "TEST"))
                             and run <= 0.10 and r["BOTH"].get("t", 0) >= 2)
    if "--c1" in sys.argv:
        T = all_trades["C1"]
        agree, days = [], lab.days
        for q in T.itertuples():
            f = lab.fr[q.coin]
            d = q.t.floor("D")
            w = float(lab.w[q.coin].get(d, 0.0)) if abs(float(f["z24"].get(d, 0.0))) >= 0.75 else 0.0
            agree.append(np.sign(w) * q.side)
        a = np.array(agree)
        import crowd_economics as ce
        parts = []
        for s in ca.REF:
            f = lab.fr[s]
            w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
            n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(n)
        crowd = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        c1d = T.groupby(T.t.dt.floor("D"))["net"].sum().reindex(crowd.index).fillna(0.0)
        win = (crowd.index >= le.D0) & (crowd.index < le.END)
        res["c1_vs_crowd"] = dict(trades=len(T), same_dir_as_crowd=round(float((a > 0).mean()), 2), opposite=round(float((a < 0).mean()), 2),
                                  crowd_flat=round(float((a == 0).mean()), 2), daily_corr=round(float(c1d[win].corr(crowd[win])), 2),
                                  bps_when_same=round(float(T.net[a > 0].mean() * 1e4), 1) if (a > 0).any() else None,
                                  bps_when_crowd_flat_or_opposite=round(float(T.net[a <= 0].mean() * 1e4), 1) if (a <= 0).any() else None)
        print("C1 vs CROWD", res["c1_vs_crowd"], flush=True)
    print("events", res["events"], flush=True)
    for k_, r in res["rules"].items():
        print(f"{k_}: KURMA {r['KURMA']} | TEST {r['TEST']} | BOTH t {r['BOTH'].get('t')} p {r['BOTH'].get('p')} holm {r['holm_p']} | accepted {r['accepted']}", flush=True)
    (out / ("liquidation_c1_combos.json" if "--c1" in sys.argv else "liquidation_combos.json")).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
